import torch
import numpy as np
import pandas as pd


GPUS = [1]
if torch.cuda.is_available():
    os.environ['CUDA_VISIBLE_DEVICES'] = '0, 1'
    device_name = "cuda:%s" % GPUS[0] if len(GPUS) == 1 else "cuda"
else:
    device_name = 'cpu'
device = torch.device(device_name)


def train_epoch(train_dataloader, model, criterion, optim):
    model.train()
    train_loss = []
    for idx, t_l in enumerate(train_dataloader):
        for batch_data in t_l:
            x1 = batch_data[0].float().to(device)
            x2 = batch_data[1].float().to(device)
            y = batch_data[2].float().to(device)
            out = model(x1, x2)
            loss = criterion(out, y)
            optim.zero_grad()
            loss.backward()
            optim.step()
            train_loss.append(loss.item())
    return np.mean(train_loss)


def eval_epoch(vali_loader, model, criterion):
    vali_loss = []
    model.eval()
    with torch.no_grad():
        for idx, batch_data in enumerate(vali_loader):
            x1 = batch_data[0].float().to(device)
            x2 = batch_data[1].float().to(device)
            y = batch_data[2].float().to(device)
            out = model(x1, x2)
            loss = criterion(out, y)
            vali_loss.append(loss.item())
    return np.mean(vali_loss)


def model_test(test_loader, model):
    pred_freeze = pd.DataFrame()
    model.eval()
    with torch.no_grad():
        for idx, batch_data in enumerate(test_loader):
            x1 = batch_data[0].float().to(device)
            x2 = batch_data[1].float().to(device)
            y = batch_data[2].float().to(device)
            out = model(x1, x2)
            pred_freeze = pred_freeze.append({'date': test_loader.dataset.date_list[idx+1],
                                              'is_frozen': y.item(),
                                              'pred_frozen': out.item()
                                              },
                                             ignore_index=True)
    return pred_freeze
