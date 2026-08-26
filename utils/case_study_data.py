import os
import re

import lightning as L
import numpy as np
import pandas as pd
import torch

from utils.case_study_logger import get_case_study_logger


class EhrDataset(torch.utils.data.Dataset):
    def __init__(self, data_path, mode='train'):
        super().__init__()
        logger = get_case_study_logger()
        self.data_path = data_path
        self.mode = mode
        self.time_stamp = None # Initialize time_stamp attribute
        try:
            self.x_dynamic = pd.read_pickle(os.path.join(data_path,f'{mode}_x.pkl'))
            self.x_static = pd.read_pickle(os.path.join(data_path,f'{mode}_x_static.pkl'))
            self.label = pd.read_pickle(os.path.join(data_path,f'{mode}_y.pkl'))
            self.pid = pd.read_pickle(os.path.join(data_path,f'{mode}_pid.pkl'))
            # self.time_interval = pd.read_pickle(os.path.join(data_path, f'{mode}_time_interval.pkl'))
            try:
                time_interval_path = os.path.join(data_path, f'{mode}_time_interval.pkl')
                self.time_interval = pd.read_pickle(time_interval_path)
                logger.info(f"'{mode}' dataset: Found and loaded time_interval.pkl.")
            except FileNotFoundError:
                self.time_interval = None
                logger.info(f"'{mode}' dataset: time_interval.pkl not found. Proceeding without it.")
            try:
                mask_path = os.path.join(data_path, f'{mode}_y_nan_mask.pkl')
                self.mask_nan = pd.read_pickle(mask_path)
                logger.info(f"'{mode}' dataset: Found and loaded y_nan_mask.pkl.")
            except FileNotFoundError:
                self.mask_nan = None
                logger.info(f"'{mode}' dataset: y_nan_mask.pkl not found. Proceeding without it.")
            try:
                pregnant_week_path = os.path.join(data_path, f'{mode}_pregnant_week.pkl')
                self.pregnant_week = pd.read_pickle(pregnant_week_path)
                logger.info(f"'{mode}' dataset: Found and loaded pregnant_week.pkl.")
            except FileNotFoundError:
                # If the file does not exist, set self.pregnant_week to None and log a prompt message
                self.pregnant_week = None
                logger.info(f"'{mode}' dataset: pregnant_week.pkl not found. Proceeding without it.")
            # Load timestamps only in test mode
            if mode == 'test':
                timestamp_path = os.path.join(data_path, 'test_time_stamp.pkl')
                if os.path.exists(timestamp_path):
                    self.time_stamp = pd.read_pickle(timestamp_path)
                    logger.info(f"成功加载时间戳数据: {timestamp_path}")
                    # Make sure the timestamp list matches the number of patients
                    if len(self.time_stamp) != len(self.pid):
                        logger.info(f"警告: test_time_stamp.pkl 中的记录数 ({len(self.time_stamp)}) "
                                f"与 test_pid.pkl 中的患者数 ({len(self.pid)}) 不匹配。")
                        self.time_stamp = None # Set to None to avoid subsequent errors
                else:
                    logger.info(f"警告: 在路径 {data_path} 中未找到 test_time_stamp.pkl 文件。将 time_stamp 设为 None。")
                    self.time_stamp = None

            # Make sure lab_dim and demo_dim can be inferred from loaded data or provided in config
            if len(self.x_dynamic) > 0 and len(self.x_dynamic[0]) > 0:
                self.inferred_lab_dim = len(self.x_dynamic[0][0]) if isinstance(self.x_dynamic[0][0], (list, pd.Series)) else self.x_dynamic[0][0].shape[-1] if isinstance(self.x_dynamic[0][0], torch.Tensor) else None
            else:
                self.inferred_lab_dim = None # cannot be inferred
            if len(self.x_static) > 0:
                 self.inferred_demo_dim = len(self.x_static[0]) if isinstance(self.x_static[0], (list, pd.Series)) else self.x_static[0].shape[-1] if isinstance(self.x_static[0], torch.Tensor) else None
            else:
                self.inferred_demo_dim = None # cannot be inferred

        except FileNotFoundError as e:
            logger.info(f"错误：在路径 {data_path} 中找不到模式为 '{mode}' 的 Pickle 文件。具体错误: {e}")
            self.x_dynamic, self.x_static, self.label, self.pid = [], [], [], []
            self.inferred_lab_dim, self.inferred_demo_dim = None, None

    def __len__(self):
        return len(self.label)

    def __getitem__(self, index):
        if not self.label:
            raise IndexError("数据集为空或未正确加载")
        x_dynamic = self.x_dynamic[index]
        x_static = self.x_static[index]
        label = self.label[index]
        pid = self.pid[index]
        # time_interval = self.time_interval[index]
        # --- 4. Prepare mask data based on whether self.mask_nan exists ---
        seq_len=np.array(label).shape[0]
        if self.mask_nan is not None:
            mask = self.mask_nan[index]
        else:
            mask = np.zeros(seq_len, dtype=np.uint8) # Use uint8 or bool type
        if self.time_interval is not None:
            time_interval = self.time_interval[index]
        else:
            time_interval = np.zeros(seq_len, dtype=np.float32)
        if self.pregnant_week is not None:
            pregnant_week = self.pregnant_week[index]
        else:
            pregnant_week = np.zeros(seq_len, dtype=np.float32)
        current_time_stamps = self.time_stamp[index] if self.time_stamp is not None and index < len(self.time_stamp) else None

        return x_dynamic, x_static, label, pid, mask,time_interval,current_time_stamps,pregnant_week


class EhrDataModule(L.LightningDataModule):
    def __init__(self, data_path, batch_size=32, config=None): # Add config to get dims
        super().__init__()
        self.data_path = data_path
        self.batch_size = batch_size
        self.config = config

        self.train_dataset = EhrDataset(self.data_path, mode="train")
        self.val_dataset = EhrDataset(self.data_path, mode='val')
        # self.test_dataset = EhrDataset(self.data_path, mode='test')

        # Do not load all datasets here immediately; instead, load them later in the setup() method.
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

        # Logic for inferring dimensions
        self.inferred_lab_dim = None
        self.inferred_demo_dim = None

    def setup(self, stage: str = None):
        """
        在 fit, validate, test 等阶段被调用，是加载数据的理想位置。
        """
        logger = get_case_study_logger()
        logger.info(f"Setting up data for stage '{stage}' from path: {self.data_path}")

        # Now load the dataset here, self.data_path will be the correct path
        self.train_dataset = EhrDataset(self.data_path, mode="train")
        self.val_dataset = EhrDataset(self.data_path, mode='val')
        self.test_dataset = EhrDataset(self.data_path, mode='test')

        # Infer dimensions from training set
        if self.train_dataset and len(self.train_dataset.x_dynamic) > 0:
            self.inferred_lab_dim = len(self.train_dataset.x_dynamic[0][0])
            self.inferred_demo_dim = len(self.train_dataset.x_static[0])
            if self.config:
                self.config["lab_dim"] = self.inferred_lab_dim
                self.config["demo_dim"] = self.inferred_demo_dim
            logger.info(f"DataModule inferred/updated dims: lab_dim={self.inferred_lab_dim}, demo_dim={self.inferred_demo_dim}")

    def train_dataloader(self):
        return torch.utils.data.DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True , collate_fn=self.pad_collate, num_workers=6)

    def val_dataloader(self):
        return torch.utils.data.DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False , collate_fn=self.pad_collate, num_workers=6)

    def test_dataloader(self):
        return torch.utils.data.DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False , collate_fn=self.pad_collate, num_workers=6)

    def pad_collate(self, batch):
        x_dynamic_list, x_static_list, y_list, pid_list,mask_nan, time_interval, time_stamps, pregnant_week= zip(*batch)
        processed_x_dynamic = []
        for x_seq in x_dynamic_list:
            if len(x_seq) == 0: # To handle the case of empty sequences, if lab_dim is defined in config, use it to create an "empty" time step of all zeros, otherwise this may indicate a data problem
                lab_dim_from_config = self.config.get("lab_dim", 0) if self.config else 0
                if lab_dim_from_config > 0:
                    processed_x_dynamic.append(torch.zeros((1, lab_dim_from_config), dtype=torch.float32)) # [1, lab_dim]
                else: # If lab_dim cannot be determined, it cannot be populated correctly
                    processed_x_dynamic.append(torch.empty((0), dtype=torch.float32)) # as a mark
            else:
                processed_x_dynamic.append(torch.tensor(x_seq, dtype=torch.float32))

        # Filter out entries that result in an empty sequence, which cannot be processed by pad_sequence
        valid_indices = [i for i, x in enumerate(processed_x_dynamic) if x.numel() > 0 and x.ndim >= 2] # Make sure it is at least 2D (seq_len, features)

        if not valid_indices:
            raise ValueError("pad_collate 中的批次不包含任何有效数据。")

        # Only process valid entries
        x_dynamic_valid = [processed_x_dynamic[i] for i in valid_indices]
        x_static_valid = [x_static_list[i] for i in valid_indices]
        y_valid = [y_list[i] for i in valid_indices]
        pid_valid = [pid_list[i] for i in valid_indices]
        lens_valid = torch.as_tensor([len(x) for x in x_dynamic_valid])
        mask_nan_valid = [mask_nan[i] for i in valid_indices]
        pregnant_week_valid = [pregnant_week[i] for i in valid_indices]
        time_interval = [torch.tensor(i) for i in time_interval]

        x_dynamic_pad = torch.nn.utils.rnn.pad_sequence(x_dynamic_valid, batch_first=True, padding_value=0.0)

        # y is usually a scalar or fixed-length vector, depending on the task
        # If y is a sequence and padding is also required:
        y_tensors = [torch.tensor(y_i, dtype=torch.float32) for y_i in y_valid]
        y_pad = torch.nn.utils.rnn.pad_sequence(y_tensors, batch_first=True, padding_value=0.0)
        x_static_tensor = torch.tensor(x_static_valid, dtype=torch.float32)
        mask_nan = [[[i] for i in mask] for mask in mask_nan_valid]
        pregnant_week = [torch.tensor(week) for week in pregnant_week_valid]
        # time_stamps = [torch.tensor(ts) for ts in time_stamps]
        mask_nan=[torch.tensor(mask) for mask in mask_nan]
        mask_nan_pad = torch.nn.utils.rnn.pad_sequence(mask_nan, batch_first=True, padding_value=0)
        time_interval_pad = torch.nn.utils.rnn.pad_sequence(time_interval, batch_first=True, padding_value=0)
        pregnant_week_pad = torch.nn.utils.rnn.pad_sequence(pregnant_week, batch_first=True, padding_value=0)
        # time_stamps_pad = torch.nn.utils.rnn.pad_sequence(time_stamps, batch_first=True, padding_value=0)
        numeric_pid_list_valid = []
        for p_str in pid_valid:
            cleaned_p = re.sub(r'\D', '', str(p_str))
            if cleaned_p: numeric_pid_list_valid.append(int(cleaned_p))
            else: numeric_pid_list_valid.append(-1)

        return x_dynamic_pad, x_static_tensor, y_pad, lens_valid, torch.LongTensor(numeric_pid_list_valid), mask_nan_pad.float(),time_interval_pad.float().cpu(),pregnant_week_pad.float().cpu() # ,time_stamps_pad.float().cpu()


def get_preprocessed_patient_data(dataset_path_for_fold, target_patient_id_str, config, dataset_mode='train'):
    logger = get_case_study_logger(config, 'case_study_data_loading')

    # --- DEBUG: Log the received config and dataset_path at the function entry ---
    logger.info(f"[DEBUG in get_preprocessed_patient_data] 函数启动, 接收到的 config['fold'] = {config.get('fold')}")
    logger.info(f"[DEBUG in get_preprocessed_patient_data] 接收到的 dataset_path_for_fold = {dataset_path_for_fold}")
    # ------------------------------------------------------------------

    logger.info(f"--- 开始为患者加载数据: {target_patient_id_str}, 数据集模式: {dataset_mode} ---")
    logger.info(f"--- 数据集基础路径: {dataset_path_for_fold} ---")
    ehr_dataset_instance = EhrDataset(dataset_path_for_fold, mode=dataset_mode)
    if len(ehr_dataset_instance) == 0:
        logger.info(f"警告：路径 {dataset_path_for_fold} 下，模式 '{dataset_mode}' 的数据集为空或加载失败。尝试 'train' 模式...")
        ehr_dataset_instance = EhrDataset(dataset_path_for_fold, mode='train')
        if len(ehr_dataset_instance) == 0:
            logger.info(f"警告：路径 {dataset_path_for_fold} 下，模式 'train' 的数据集也为空或加载失败。尝试 'val' 模式...")
            ehr_dataset_instance = EhrDataset(dataset_path_for_fold, mode='val')
            if len(ehr_dataset_instance) == 0:
                logger.info(f"错误：所有模式 ('train', 'val', 'test') 的数据集均为空或加载失败。")
                return []
    patient_full_dynamic_sequence = None
    patient_static_features = None
    patient_time_stamps = None # New: Timestamp sequence for storing patients
    patient_pregnant_weeks = None
    patient_found = False
    patient_y= None

    for i in range(len(ehr_dataset_instance)):
        x_dynamic, x_static, y,pid_from_dataset,mask_nan,time_interval,time_stamps_from_dataset,pregnant_week_from_dataset = ehr_dataset_instance[i]
        if str(pid_from_dataset) == str(target_patient_id_str):
            patient_full_dynamic_sequence = x_dynamic
            patient_static_features = x_static
            patient_y= y
            patient_time_stamps = time_stamps_from_dataset # Get timestamp
            actual_event_time = pregnant_week_from_dataset[-1] if pregnant_week_from_dataset else None
            logger.info(f'实际事件时间 (孕周): {actual_event_time}')
            patient_found = True
            patient_time_interval = time_interval # Get time interval
            patient_pregnant_weeks = pregnant_week_from_dataset # Get gestational age information
            logger.info(f"找到患者 {target_patient_id_str}。动态序列长度: {len(patient_full_dynamic_sequence)}。静态特征维度: {len(patient_static_features) if patient_static_features is not None and hasattr(patient_static_features, '__len__') else 'N/A'}.")
            if patient_time_stamps:
                logger.info(f"获取到该患者的时间戳 {len(patient_time_stamps)} 个。")
            else:
                logger.info(f"警告：未获取到患者 {target_patient_id_str} 的时间戳数据。X轴将使用 'TimeStep_X'。")
            break

    if not patient_found:
        logger.info(f"错误：未在数据集中找到患者ID {target_patient_id_str} (尝试的模式: {ehr_dataset_instance.mode})。")
        return []

    patient_records_for_model = []
    if not hasattr(patient_full_dynamic_sequence, '__iter__') or not patient_full_dynamic_sequence : # Check if iterable and non-null
        logger.info(f"错误: 患者 {target_patient_id_str} 的动态序列数据格式不正确或为空。")
        return []


    try:
        static_tensor_unbatched = torch.tensor(patient_static_features, dtype=torch.float32)
        static_input_batched = static_tensor_unbatched.unsqueeze(0) # Shape: [1, demo_dim]
    except Exception as e:
        logger.info(f"错误：转换患者静态特征为张量时失败: {e}. 特征: {patient_static_features}")
        return []

    for k in range(len(patient_full_dynamic_sequence)):
        current_cumulative_dynamic_sequence = patient_full_dynamic_sequence[0 : k+1]
        # current_y= patient_y[0 : k+1]
        current_seq_len = len(current_cumulative_dynamic_sequence)
        current_cumulative_time_interval = patient_time_interval[0 : k+1]
        time_identifier = None # initialization
        if patient_time_stamps and k < len(patient_time_stamps):
            time_identifier = patient_time_stamps[k] # Use the Timestamp object directly
        else:
            # If timestamps are missing, logical step names are still used, but ideally all steps should have timestamps
            time_identifier = f"TimeStep_{k+1}"
            if k == 0: # Only log a warning the first time a missing is encountered
                 logger.info(f"警告：患者 {target_patient_id_str} 的时间戳数据不足或缺失。将使用 'TimeStep_X' 作为X轴回退方案。")

        try:
            # Assume current_cumulative_dynamic_sequence is a list of lists, each inner list being a feature of that point in time
            # They need to be stacked into a tensor of [current_seq_len, lab_dim]
            dynamic_tensor_unbatched = torch.tensor(current_cumulative_dynamic_sequence, dtype=torch.float32)
            dynamic_input_batched = dynamic_tensor_unbatched.unsqueeze(0) # Shape: [1, current_seq_len, lab_dim]

            time_interval_unbatched = torch.tensor(current_cumulative_time_interval, dtype=torch.float32)
            time_interval_input_batched = time_interval_unbatched.unsqueeze(0) # Shape:
        except Exception as e:
            logger.info(f"错误：转换患者动态特征（时间点 {time_identifier}）为张量时失败: {e}")
            logger.info(f"当前累积动态序列的片段 (前2个元素): {current_cumulative_dynamic_sequence[:2]}")
            continue

        lengths_input_batched = torch.LongTensor([current_seq_len]) # Shape: [1]

        # Prepare the model input dictionary, the key names should match the parameter names of the DlPipeline1.forward method
        model_input_dict = {
            "x": dynamic_input_batched,         # 'x' corresponding to DlPipeline1.forward
            "x_static": static_input_batched, # 'x_static' corresponding to DlPipeline1.forward
            # 'y':y_input_batched,
            "lens": lengths_input_batched,   # 'lens' corresponding to DlPipeline1.forward
            "time_interval": time_interval_input_batched # New: time interval input
        }
        # time_identifier is the current time point, and model_input_dict contains the features and length up to the current time step.
        patient_records_for_model.append((time_identifier, model_input_dict))

    if not patient_records_for_model and patient_found:
        logger.info(f"警告: 找到了患者 {target_patient_id_str}，但未能成功处理其任何时间点的数据。")
    return patient_records_for_model,patient_y,actual_event_time,patient_pregnant_weeks
