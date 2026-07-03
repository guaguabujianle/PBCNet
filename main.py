import os
os.environ['CUDA_VISIBLE_DEVICES'] = "1"
from utils.erase_dataloader import *
import random
from utils.criterion import MyCriterion
from torch.utils.data import DataLoader
from utils.metric import DSC
from model.model import PBCNet
from model.ema import ModelEMA
from pathlib import Path
from tensorboardX import SummaryWriter


def get_dataloader(img_size=256, batch_size=8,fold=0):
    tf_train = JointTransform2D(img_size=img_size, low_img_size=128, ori_size=img_size, crop=None, p_flip=0.5, p_rota=0.5,
                                p_scale=0.5, p_gaussn=0.0,
                                p_contr=0.0, p_gama=0.0, p_distor=0.0, color_jitter_params=None,
                                long_mask=True)  # image reprocessing
    tf_val = JointTransform2D(img_size=img_size, low_img_size=128, ori_size=img_size, crop=None, p_flip=0.0,
                              color_jitter_params=None, long_mask=True)

    train_split = f"train_fold_{fold}"
    val_split = f"val_fold_{fold}"

    trainfold = ImageToImage2D("./data/train", train_split, tf_train, img_size=256,erase=True)
    valfold = ImageToImage2D("./data/train", val_split, tf_val, img_size=256,erase=False)


    trainloader = DataLoader(trainfold, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    valloader = DataLoader(valfold, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    root_path = Path('./data/psfhs1/testdataset')
    image_files = np.array([(root_path / Path("image_mha") / Path(str(i).zfill(5) + '.mha')) for i in range(1, 701)])
    label_files = np.array([(root_path / Path("label_mha") / Path(str(i).zfill(5) + '.mha')) for i in range(1, 701)])
    with open("./data/psfhs1/test.txt", "r") as file:
        lines = file.readlines()
    test_index = [int(line.strip().split("/")[-1]) - 1 for line in lines]
    tf_test = JointTransform2D(img_size=img_size, low_img_size=128,
                               ori_size=img_size, crop=None, p_flip=0.0, color_jitter_params=None, long_mask=True)
    testdataset = Fetal_dataset(transform=tf_test,
                                list_dir=(image_files[np.array(test_index)], label_files[np.array(test_index)]))

    testloader = DataLoader(testdataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

    return trainloader, valloader,testloader


def main():
    # ========================== set random seed ===========================#
    seed_value = 2024  # the number of seed
    np.random.seed(seed_value)  # set random seed for numpy
    random.seed(seed_value)  # set random seed for python
    os.environ['PYTHONHASHSEED'] = str(seed_value)  # avoid hash random
    torch.manual_seed(seed_value)  # set random seed for CPU
    torch.cuda.manual_seed(seed_value)  # set random seed for one GPU
    torch.cuda.manual_seed_all(seed_value)  # set random seed for all GPU
    torch.backends.cudnn.deterministic = True  # set random seed for convolution

    fix = "PBCNet"
    BATCH_SIZE = 32
    NUM_EPOCHS = 150
    BASE_LEARNING_RATE = 0.0001
    IMG_SIZE = 256
    MAX_GAP = 20
    EMA_DECAY = 0.999
    EMA_WARMUP_STEPS = 500
    gap = 0
    
    os.makedirs("./tsboardx", exist_ok=True)
    summary_val = SummaryWriter(log_dir=f"tsboardx/{fix}")
    
    os.makedirs('./checkpoints', exist_ok=True)
    os.makedirs(f'./checkpoints/{fix}', exist_ok=True)

    # ========================== get model, dataloader, optimizer and so on =========================#
    model = PBCNet()

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=BASE_LEARNING_RATE,
                                  betas=(0.9, 0.999), weight_decay=0.01)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    ema = ModelEMA(model, decay=EMA_DECAY, device=device, warmup_steps=EMA_WARMUP_STEPS)

    dataset_train, dataset_val,dataset_test = get_dataloader(IMG_SIZE, BATCH_SIZE)

    criterion = MyCriterion(boundary_weight=1.0)  # combined loss function
    evalue = DSC()  # metric to find best model


    best_val_score = -float('inf')
    best_test_score = -float('inf')
    
    best_val_dice = []
    best_test_dice = []
    train_losses = []
    val_scores = []

    # ========================== training =============================#
    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_train_loss = []
        epoch_boundary_loss = []
        for batch_idx, sample in enumerate(dataset_train):
            imgs = sample['image'].to(dtype=torch.float32, device=device)  # (BS, 3, 256, 256)
            masks = sample['label'].to(device=device).squeeze(1)  # (BS,256,256)   0: background 1:ps 2:fh

            preds = model(imgs)
            train_loss = criterion(preds, masks, model.boundary_maps)

            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()
            ema.update(model)

            epoch_train_loss.append(train_loss.detach().cpu().numpy())
            if criterion.last_boundary_loss is not None:
                epoch_boundary_loss.append(criterion.last_boundary_loss.cpu().numpy())

        train_loss_score = np.mean(epoch_train_loss)
        train_boundary_loss_score = np.mean(epoch_boundary_loss)
        train_losses.append(train_loss_score)

        ema.eval()
        ls_dc_ps_val = []
        ls_dc_fh_val = []
        loss_val = []
        boundary_loss_val = []
        with torch.no_grad():
            for batch_idx, sample in enumerate(dataset_val):
                imgs = sample['image'].to(dtype=torch.float32, device=device)  # (BS,3,512,512)
                masks = sample['label'].to(device=device).squeeze(1)  # (BS,512,512)
                preds = ema(imgs)
                val_loss = criterion(preds, masks, ema.module.boundary_maps)

                ps,fh = evalue(preds, masks)
                loss_val.append(val_loss.detach().cpu().numpy())
                if criterion.last_boundary_loss is not None:
                    boundary_loss_val.append(criterion.last_boundary_loss.cpu().numpy())
                ls_dc_ps_val.append(ps.detach().cpu().numpy())
                ls_dc_fh_val.append(fh.detach().cpu().numpy())
            fh_score_val = np.mean(ls_dc_fh_val)
            ps_score_val = np.mean(ls_dc_ps_val)
            loss_score_val = np.mean(loss_val)
            boundary_loss_score_val = np.mean(boundary_loss_val)
            val_monitor_score = (ps_score_val + fh_score_val) / 2

        ls_dc_ps_test = []
        ls_dc_fh_test = []
        loss_test = []
        boundary_loss_test = []
        with torch.no_grad():
            for batch_idx, sample in enumerate(dataset_test):
                imgs = sample['image'].to(dtype=torch.float32, device=device)  # (BS,3,512,512)
                masks = sample['label'].to(device=device).squeeze(1)  # (BS,512,512)
                preds = ema(imgs)
                test_loss = criterion(preds, masks, ema.module.boundary_maps)
                ps, fh = evalue(preds, masks)
                loss_test.append(test_loss.detach().cpu().numpy())
                if criterion.last_boundary_loss is not None:
                    boundary_loss_test.append(criterion.last_boundary_loss.cpu().numpy())
                ls_dc_ps_test.append(ps.detach().cpu().numpy())
                ls_dc_fh_test.append(fh.detach().cpu().numpy())

            ps_score_test = np.mean(ls_dc_ps_test)
            fh_score_test = np.mean(ls_dc_fh_test)
            loss_score_test = np.mean(loss_test)
            boundary_loss_score_test = np.mean(boundary_loss_test)
            test_monitor_score = (ps_score_test + fh_score_test) / 2
        summary_val.add_scalars('dice_ps', {'val':ps_score_val,'test':ps_score_test}, epoch + 1)
        summary_val.add_scalars('dice_fh', {'val':fh_score_val,'test':fh_score_test}, epoch + 1)
        summary_val.add_scalars('loss', {'val':loss_score_val,'test':loss_score_test}, epoch + 1)
        summary_val.add_scalars(
            'boundary_loss',
            {'train': train_boundary_loss_score, 'val': boundary_loss_score_val, 'test': boundary_loss_score_test},
            epoch + 1
        )
        summary_val.add_scalars('mean_dice', {'val':val_monitor_score,'test':test_monitor_score}, epoch + 1)
        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
            f"train_loss={train_loss_score:.5f} "
            f"boundary_loss_train={train_boundary_loss_score:.5f} "
            f"boundary_loss_val={boundary_loss_score_val:.5f} boundary_loss_test={boundary_loss_score_test:.5f} "
            f"val_loss={loss_score_val:.5f} test_loss={loss_score_test:.5f} "
            f"val_dice_ps={ps_score_val:.5f} test_dice_ps={ps_score_test:.5f} "
            f"val_dice_fh={fh_score_val:.5f} test_dice_fh={fh_score_test:.5f} "
            f"val_mean_dice={val_monitor_score:.5f} test_mean_dice={test_monitor_score:.5f}"
        )

        checkpoint = {
            'epoch': epoch+1,
            'model_state_dict': ema.state_dict(),
            'raw_model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss_val': loss_score_val,
            'loss_test':loss_score_test,
            'boundary_loss_train': train_boundary_loss_score,
            'boundary_loss_val': boundary_loss_score_val,
            'boundary_loss_test': boundary_loss_score_test,
            'dice_ps_val':ps_score_val,
            'dice_ps_test':ps_score_test,
            'dice_fh_val':fh_score_val,
            'dice_fh_test':fh_score_test,
            'mean_dice_val': val_monitor_score,
            'mean_dice_test': test_monitor_score,
            'ema_decay': ema.decay,
            'ema_updates': ema.num_updates,
        }
        epoch_ckpt = (
            f"./checkpoints/{fix}/epoch{epoch + 1:03d}_"
            f"psVal{ps_score_val:.5f}_fhVal{fh_score_val:.5f}_"
            f"psTest{ps_score_test:.5f}_fhTest{fh_score_test:.5f}.pt"
        )
        torch.save(checkpoint, epoch_ckpt)

        if val_monitor_score > best_val_score:
            best_val_score = val_monitor_score
            best_test_score = test_monitor_score
            best_val_dice = [ps_score_val,fh_score_val]
            best_test_dice = [ps_score_test,fh_score_test]

            torch.save(checkpoint, f"./checkpoints/{fix}/best_model.pt")
            print(
                f"Updated best_model.pt at epoch {epoch + 1}: "
                f"val_mean_dice={val_monitor_score:.5f}, test_mean_dice={test_monitor_score:.5f}"
            )

            gap = 0
        else:
            gap += 1
            if gap >= MAX_GAP:
                print(f"[Training Break] Epoch: [{epoch}/{NUM_EPOCHS}]")
                print(f"Getting Best score:")
                print(f"Mean Dice: val={best_val_score:.5f} || test={best_test_score:.5f}")
                print(f"Dice PS: val={best_val_dice[0]:.5f} || test={best_test_dice[0]:.5f}")
                print(f"Dice FH: val={best_val_dice[1]:.5f} || test={best_test_dice[1]:.5f}")
                break
    print(f"[Training Break] Epoch: [{epoch}/{NUM_EPOCHS}]")
    print(f"Getting Best score:")
    if best_val_dice:
        print(f"Mean Dice: val={best_val_score:.5f} || test={best_test_score:.5f}")
        print(f"Dice PS: val={best_val_dice[0]:.5f} || test={best_test_dice[0]:.5f}")
        print(f"Dice FH: val={best_val_dice[1]:.5f} || test={best_test_dice[1]:.5f}")
    else:
        print("No validation checkpoint was evaluated.")
                

if __name__ == '__main__':
    main()
