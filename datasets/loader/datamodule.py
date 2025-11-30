import os
import numpy as np
import lightning as L
import pandas as pd
import torch
import torch.utils.data as data
import re

class EhrDataset(data.Dataset):
    def __init__(self, data_path, mode='train',teacher=False,shared_idx=None, private_idx=None):
        super().__init__()
        self.x_dynamic = pd.read_pickle(os.path.join(data_path,f'{mode}_x.pkl'))
        self.x_static = pd.read_pickle(os.path.join(data_path,f'{mode}_x_static.pkl'))
        self.label = pd.read_pickle(os.path.join(data_path,f'{mode}_y.pkl'))
        self.pid = pd.read_pickle(os.path.join(data_path,f'{mode}_pid.pkl'))
        try:
            self.time_interval = pd.read_pickle(os.path.join(data_path,f'{mode}_time_interval.pkl'))
        except FileNotFoundError:
            self.time_interval = None
            print(f"'{mode}' dataset: time_interval.pkl not found. Proceeding without it.")
        try:
            self.missing_mask = pd.read_pickle(os.path.join(data_path, f'{mode}_missing_mask.pkl'))
        except FileNotFoundError:
            self.missing_mask = [np.zeros(np.array(label).shape[0], dtype=np.uint8) for label in self.label]
            print(f"'{mode}' dataset: missing_mask.pkl not found. Proceeding with default missing masks.")

        try:
            mask_path = os.path.join(data_path, f'{mode}_y_nan_mask.pkl')
            self.mask_nan = pd.read_pickle(mask_path)
            print(f"'{mode}' dataset: Found and loaded y_nan_mask.pkl.")
        except FileNotFoundError:
            self.mask_nan = None
            print(f"'{mode}' dataset: y_nan_mask.pkl not found. Proceeding without it.")
            
        if mode == 'train':
            try:
                sample_weights_path = os.path.join(data_path, f'sample_weights_clf.pkl')
                self.sample_weights_clf = pd.read_pickle(sample_weights_path)
                print(f"'{mode}' dataset: Found and loaded sample_weights_clf.pkl.")
            except FileNotFoundError:
                self.sample_weights_clf = None
                print(f"'{mode}' dataset: sample_weights_clf.pkl not found. Will use uniform weights.")
        else:
            self.sample_weights_clf = None 
            
        try:
            mask_los = os.path.join (data_path, f'{mode}_mask_nan.pkl')
            self.mask_los = pd.read_pickle(mask_los)
            self.x_dynamic = [i for i,j in zip(self.x_dynamic, self.mask_los) if any(k==0 for k in j)] 
            self.x_static = [i for i,j in zip(self.x_static, self.mask_los) if any(k==0 for k in j)]
            self.label = [i for i,j in zip(self.label, self.mask_los) if any(k==0 for k in j)]
            self.pid = [i for i,j in zip(self.pid, self.mask_los) if any(k==0 for k in j)]
            self.time_interval = [i for i,j in zip(self.time_interval, self.mask_los) if any(k==0 for k in j)]
            if self.mask_nan is not None:
                self.mask_nan = [i for i,j in zip(self.mask_nan, self.mask_los) if any(k==0 for k in j)]
            if self.sample_weights_clf is not None:
                self.sample_weights_clf = [i for i,j in zip(self.sample_weights_clf, self.mask_los) if any(k==0 for k in j)]
            print(f"'{mode}' dataset: Found and loaded mask_nan.pkl for los task.")
        except FileNotFoundError:
            self.mask_los = None
            print(f"'{mode}' dataset: mask_nan.pkl for los task not found. Proceeding without it.")
            
    def __len__(self):
        return len(self.label) # number of patients

    def __getitem__(self, index):
        x_dynamic = self.x_dynamic[index]
        x_static = self.x_static[index]
        label = self.label[index]
        pid = self.pid[index]
        if self.mask_nan is not None:
            mask = self.mask_nan[index]
        else:
            seq_len=np.array(label).shape[0]
            mask = np.zeros(seq_len, dtype=np.uint8)
        if self.time_interval is not None:
            time_interval = self.time_interval[index]
        else:
            time_interval = np.zeros(seq_len, dtype=np.float32)
        if self.missing_mask is not None:
            missing_mask = self.missing_mask[index]
        else:
            missing_mask = np.zeros(seq_len, dtype=np.uint8)
        if self.sample_weights_clf is not None:
            sample_weights = self.sample_weights_clf[index]
        else:
            sample_weights = np.ones(np.array(label).shape[0], dtype=np.float32)
        return x_dynamic, x_static, label, pid, mask, time_interval, sample_weights,missing_mask

class EhrDataModule(L.LightningDataModule):
    def __init__(self, data_path, batch_size=32,teacher=False,shared_idx = None, private_idx=None):
        super().__init__() 
        self.data_path = data_path
        self.batch_size = batch_size
        self.teacher = teacher
        self.train_dataset = EhrDataset(self.data_path, mode="train", teacher=self.teacher,shared_idx=shared_idx, private_idx=private_idx)
        self.val_dataset = EhrDataset(self.data_path, mode='val', teacher=self.teacher,shared_idx=shared_idx, private_idx=private_idx)
        self.test_dataset = EhrDataset(self.data_path, mode='test', teacher=self.teacher,shared_idx=shared_idx, private_idx=private_idx ) #小数据集不需要测试集

    def train_dataloader(self):
        multiprocessing_context='fork' if torch.backends.mps.is_available() else None
        return data.DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True , collate_fn=self.pad_collate, num_workers=8,persistent_workers=True, multiprocessing_context=multiprocessing_context)

    def val_dataloader(self):
        multiprocessing_context='fork' if torch.backends.mps.is_available() else None
        return data.DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False , collate_fn=self.pad_collate, num_workers=8,persistent_workers=True, multiprocessing_context=multiprocessing_context)

    def test_dataloader(self):
        multiprocessing_context='fork' if torch.backends.mps.is_available() else None
        return data.DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False , collate_fn=self.pad_collate, num_workers=8,persistent_workers=True, multiprocessing_context=multiprocessing_context)

    def pad_collate(self, batch):
        x_dynamic,x_static, y, pid,mask_nan, time_interval,sample_weights,missing_mask = zip(*batch)
        lens = torch.as_tensor([len(x) for x in x_dynamic])
        # convert to tensor
        sample_weights = [[[j] for j in i] for i in sample_weights]
        sample_weights = [torch.tensor(i) for i in sample_weights]
        time_interval = [torch.tensor(i) for i in time_interval]
        x_dynamic = [torch.tensor(x) for x in x_dynamic]
        missing_mask = [torch.tensor(i) for i in missing_mask]
        y = [torch.tensor(y) for y in y]
        mask_nan = [[[i] for i in mask] for mask in mask_nan]
        mask_nan = [torch.tensor(mask) for mask in mask_nan]
        numeric_pid = []
        for p_str in pid:
            cleaned_p = re.sub(r'\D', '', str(p_str))
            if cleaned_p:
                numeric_pid.append(int(cleaned_p))
        x_dynamic_pad = torch.nn.utils.rnn.pad_sequence(x_dynamic, batch_first=True, padding_value=0)
        missing_mask_pad = torch.nn.utils.rnn.pad_sequence(missing_mask, batch_first=True, padding_value=0)
        y_pad = torch.nn.utils.rnn.pad_sequence(y, batch_first=True, padding_value=0)
        mask_nan_pad = torch.nn.utils.rnn.pad_sequence(mask_nan, batch_first=True, padding_value=0)
        sample_weights = torch.nn.utils.rnn.pad_sequence(sample_weights, batch_first=True, padding_value=0)
        time_interval_pad = torch.nn.utils.rnn.pad_sequence(time_interval, batch_first=True, padding_value=0)
        return x_dynamic_pad.float().cpu(),torch.FloatTensor(x_static).cpu(), y_pad.float().cpu(),\
            torch.LongTensor(lens).cpu(), torch.LongTensor(numeric_pid).cpu(),mask_nan_pad.float().cpu(),\
            time_interval_pad.float().cpu(),sample_weights.float().cpu(),missing_mask_pad.float().cpu()
