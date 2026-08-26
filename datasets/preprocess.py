import importlib
import itertools
import logging
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, train_test_split
from datasets.tools import forward_fill_pipeline_dynamic_static, normalize_df_with_statistics, normalize_y_reg
from utils.analyze_and_compare_groups import analyze_and_compare_groups
from utils.analyze_parity_stats import analyze_parity_statistics
from utils.baseline_info_stats import create_delivery_baseline_table
from utils.analyze_preeclampsia import analyze_preeclampsia
from utils.dynamic_feature_statistics import create_dynamic_feature_statistics_plot
from utils.figure_paths import build_figure_save_dir, normalize_dataset_folder
from utils.final_training_export import export_final_training_dataset
from utils.get_logger import get_logger
from utils.robust_ttest import robust_ttest
from utils.set_font import DEFAULT_FONT_SIZE, set_font
from utils.create_dynamic_visit_stats_table import create_dynamic_visit_stats_table_fixed
from utils.time_interval_features import create_time_interval_dataframe
from datasets.global_var import cols
set_font()

seed = 42

date = '260522_twin'
raw_data_path = Path("datasets/datasets/Obstetrics/raw")
dataset_to_process = "twin"
# Keep these switches off for the original 10-fold training pipeline.
# Enable the matching cohort switch to export processed/{date}/final for final-model training.
export_final_training_dataset_solo = True
export_final_training_dataset_twin = True

def save_preprocess_figure(fig, log_path, figure_type, file_name, logger):
    """Save a preprocess-generated figure under the unified log figure path."""
    set_font()
    figure_save_dir = build_figure_save_dir(log_path, figure_type)
    if figure_save_dir is None:
        logger.info(f"Skip saving {figure_type} figure because log_path is not set.")
        return None

    figure_path = figure_save_dir / file_name
    fig.savefig(figure_path, bbox_inches="tight")
    logger.info(f"{figure_type} figure saved to: {figure_path}")
    return figure_path

if dataset_to_process == "solo":
    # solo
    processed_data_path_solo = Path(f"datasets/datasets/Obstetrics_solo/processed/{date}")
    processed_data_path_solo.mkdir(parents=True, exist_ok=True)

    checkpoint_path_solo = Path (f"datasets/datasets/Obstetrics_solo/checkpoint/{date}") 
    checkpoint_path_solo.mkdir(parents=True, exist_ok=True)
    front_end_path_solo = Path(f"datasets/datasets/Obstetrics_solo/front_end/{date}")
    front_end_path_solo.mkdir(parents=True, exist_ok=True)
    # data_saved_for_online_platform
    test_data_path_solo = Path(f"datasets/datasets/Obstetrics_solo/test/{date}")
    test_data_path_solo.mkdir(parents=True, exist_ok=True)

    log_path_solo = Path(f"datasets/datasets/Obstetrics_solo/log/{date}")
    log_path_solo.mkdir(parents=True, exist_ok=True)
    file_name_solo = log_path_solo / f"{date}_log_file_solo.log"
    logger = get_logger(date,file_name_solo)
    logger.info('start_to_process!')
else: 
    # twin
    processed_data_path_twin = Path(f"datasets/datasets/Obstetrics_twin/processed/{date}")
    processed_data_path_twin.mkdir(parents=True, exist_ok=True)
    checkpoint_path_twin = Path (f"datasets/datasets/Obstetrics_twin/checkpoint/{date}")
    checkpoint_path_twin.mkdir(parents=True, exist_ok=True)

    front_end_path_twin = Path(f"datasets/datasets/Obstetrics_twin/front_end/{date}")
    front_end_path_twin.mkdir(parents=True, exist_ok=True)
    test_data_path_twin = Path(f"datasets/datasets/Obstetrics_twin/test/{date}")
    test_data_path_twin.mkdir(parents=True, exist_ok=True)

    log_path_twin = Path(f"datasets/datasets/Obstetrics_twin/log/{date}")
    log_path_twin.mkdir(parents=True, exist_ok=True)

    file_name_twin = log_path_twin / f"{date}_log_file_twin.log"

    logger = get_logger(date, file_name_twin)
    logger.info('start_to_process!')

# original data read
df1 = pd.read_excel(os.path.join(raw_data_path, '【结构化】产科门诊病历.xlsx'),sheet_name='mz_data1_3_tem2')
df2 = pd.read_excel(os.path.join(raw_data_path, '【结构化】产科门诊病历.xlsx'),sheet_name='Sheet2')
df3 = pd.read_excel(os.path.join(raw_data_path, '【结构化】实验室检查_整合所有指标_纵向.xlsx'))
df4 = pd.read_excel(os.path.join(raw_data_path, '【结构化】病历数据.xlsx'))
df5 = pd.read_excel(os.path.join(raw_data_path, '【结构化】宫颈长度数据_纵向.xlsx'))

obstetrics_clinic_record_1 = df1.copy()
obstetrics_clinic_record_2 = df2.copy()
labtest_record = df3.copy()
medical_record_data = df4.copy()
cervix_length_data = df5.copy()

# data alignment (sort dynamic data fitst, align it with static data, and drop the pid missing in dynamic data!)
# merge 2 clinic record datas
logger.info(f'门诊病历1数据量: {len(obstetrics_clinic_record_1)}')
logger.info(f'门诊病历1病人量: {len(obstetrics_clinic_record_1["门诊ID"].unique())}')

logger.info(f'门诊病历2数据量: {len(obstetrics_clinic_record_2)}')
logger.info(f'门诊病历2病人量: {len(obstetrics_clinic_record_2["门诊ID"].unique())}')
clinical_record = pd.merge(obstetrics_clinic_record_1, obstetrics_clinic_record_2, how='outer', on=['门诊ID','门诊日期','门诊就诊次数_不能与分娩病历匹配'])


# define the keys used for combination
merge_keys = ['门诊ID','门诊日期','门诊就诊次数_不能与分娩病历匹配']
common_original_cols = (set(obstetrics_clinic_record_1.columns) & set(obstetrics_clinic_record_2.columns)) - set(merge_keys)
cols_to_drop = []
for base_name in common_original_cols:
    col_x_name = base_name + '_x'
    col_y_name = base_name + '_y'
    if col_x_name in clinical_record.columns and col_y_name in clinical_record.columns:
        clinical_record[base_name] = clinical_record[col_x_name].combine_first(clinical_record[col_y_name])
        cols_to_drop.append(col_x_name)
        cols_to_drop.append(col_y_name)
    else:
        logger.info(f"warning: we can't find the expected suffix columns {col_x_name} or {col_y_name} in clinical_record (original column name: {base_name})")
if cols_to_drop:
    clinical_record.drop(columns=cols_to_drop, inplace=True)

# column name alignment
medical_record_data_rename_mapping={'患者唯一ID':'PTID','胎儿娩出日期':'分娩日期','TOPIC':'数据主题',
                                    '分娩孕周数（临床诊断）':'分娩孕周数','分娩孕天数（临床诊断）':'分娩孕天数',
                                    '孕妇年龄':'出生日期(隐私保护)','孕妇出生日期':'距出生日期的天数','单胎新生儿性别':'单胎性别',
                                    '双胎绒毛膜性':'绒毛膜性','pre_bmi_cat4_2':'pre_bmi','末次月经_经过超声校正':'末次月经日期'}
clinical_record_rename_mapping={'门诊ID':'PTID'}
labtest_record_rename_mapping={'pid':'PTID','rd':'报告时间','cs':'分娩时的住院次数','CL':'Cl','GLU':'FPG'}

cervix_length_data_rename_mapping={'pid':'PTID','cs':'分娩时的住院次数','宫颈长度测量日期':'报告时间','宫颈长度':'CL'}

# change the cervical report times to midnight for easier subsequent merging
clinical_record.rename(columns=clinical_record_rename_mapping,inplace=True)
labtest_record.rename(columns=labtest_record_rename_mapping,inplace=True)
medical_record_data.rename(columns=medical_record_data_rename_mapping,inplace=True)
cervix_length_data.rename(columns=cervix_length_data_rename_mapping,inplace=True)
cervix_length_data['报告时间'] = pd.to_datetime(cervix_length_data['报告时间']).dt.normalize()

# data stats
logger.info(f'初始门诊病历数据量: {len(clinical_record)}')
logger.info(f'初始门诊病历病人数量: {len(np.unique(clinical_record["PTID"]))}')
logger.info(f'初始门诊病历特征数: {len(clinical_record.columns)}\n')

logger.info(f'初始实验室检查数据量: {len(labtest_record)}')
logger.info(f'初始实验室检查病人数量: {len(labtest_record["PTID"].unique())}')
logger.info(f'初始实验室检查特征数: {len(labtest_record.columns)}\n')

logger.info(f'初始病历数据量: {len(medical_record_data)}')
logger.info(f'初始病历病人数量: {len(medical_record_data["PTID"].unique())}')
logger.info(f'初始病历特征数: {len(medical_record_data.columns)}\n')

logger.info(f'初始宫颈长度数据量: {len(cervix_length_data)}')
logger.info(f'初始宫颈长度病人数量: {len(cervix_length_data["PTID"].unique())}')
logger.info(f'初始宫颈长度特征数: {len(cervix_length_data.columns)}')


# align cervix length data, lab tests and medical record data (3 files) using PTID and the number of times the patient has been hospitalized for delivery (delivery_hosp_count)

# create pid by PTID and delivery_hosp_count to uniquely identify each pregnant woman
labtest_record['PID'] = labtest_record['PTID'].astype(str) + '_' + labtest_record['分娩时的住院次数'].astype(str)
cervix_length_data['PID'] = cervix_length_data['PTID'].astype(str) + '_' + cervix_length_data['分娩时的住院次数'].astype(str)
medical_record_data['PID'] = medical_record_data['PTID'].astype(str) + '_' + medical_record_data['分娩时的住院次数'].astype(str)
logger.info(f'labtest_record数据量: {len(labtest_record)}')
logger.info(f'labtest_record病人数量: {len(labtest_record["PID"].unique())}')
logger.info(f'labtest_record特征数: {len(labtest_record.columns)}\n')
logger.info(f'cervix_length_data数据量: {len(cervix_length_data)}')
logger.info(f'cervix_length_data病人数量: {len(cervix_length_data["PID"].unique())}')
logger.info(f'cervix_length_data特征数: {len(cervix_length_data.columns)}\n')
logger.info(f'medical_record_data数据量: {len(medical_record_data)}')
logger.info(f'medical_record_data病人数量: {len(medical_record_data["PID"].unique())}')
logger.info(f'medical_record_data特征数: {len(medical_record_data.columns)}\n')


# filter useful static data from clinic record data

#  Use the delivery date from the medical record to subtract the outpatient visit date from the outpatient record. If the interval is less than 300 days, the record is considered valid static data for the current pregnancy (PID); otherwise, it should be excluded.

# cause here we still can't find out which outpatient record belongs to which hospitalization and PID combination, so we use outer join to process
# first we merge the outpatient record with the medical record data
df_static=pd.merge(medical_record_data, clinical_record, how='outer', on='PTID')
# delete the data missing the delivery date
df_static.dropna(subset=['分娩日期'], inplace=True)
# save the static outpatient data of the current pregnancy (regardless of preterm or not)
df_static.drop(df_static[(pd.to_datetime(df_static['分娩日期'])-pd.to_datetime(df_static['门诊日期'])).dt.days>300].index, inplace=True)
df_static.drop(columns=['PTID'], inplace=True)
# delete the PTID and delivery_hosp_count column in the dynamic data, since we have created the PID column to uniquely identify
labtest_record.drop(columns=['PTID','分娩时的住院次数'], inplace=True)
cervix_length_data.drop(columns=['PTID','分娩时的住院次数'], inplace=True)
medical_record_data.drop(columns=['PTID','分娩时的住院次数'], inplace=True)
# data stats
logger.info(f'静态数据量: {len(df_static)}')
logger.info(f'静态数据病人数量: {len(df_static["PID"].unique())}')
logger.info(f'静态数据特征数: {len(df_static.columns)}\n')


# find the time range of the dataset, we define the dataset period based on the range of “fetal delivery time.”
dataset_start_time = df_static['分娩日期'].min()
dataset_end_time = df_static['分娩日期'].max()
logger.info(f'数据集年限从{dataset_start_time}到{dataset_end_time}')


# divide the medical records into two parts: singleton and twin, and drop duplicated feature columns and rows

# manuuly delete  000694400600_4\001290299000_2\001688299800_1\002250122400_1 abnormal cases.
df_static = df_static[~df_static['PID'].isin(['000694400600_4','001290299000_2','001688299800_1','002250122400_1'])]
# retrieve the singleton and twin part in the medical record data
grouped=df_static.groupby('0单胎1双胎3三胎')
solo_static_data = grouped.get_group(0)
# retrieve the row where the column of '单双多胎整合' is singleton
solo_static_data = solo_static_data[solo_static_data['单双多胎整合'] == '单胎']
twin_static_data = pd.concat([grouped.get_group(1), grouped.get_group(3)], axis=0)
# retrieve the row where the column of '单双多胎整合' is twin
twin_static_data = twin_static_data[twin_static_data['单双多胎整合'] == '双胎']

# delete the duplicated rows and columns
labtest_record= labtest_record.loc[:,~labtest_record.columns.duplicated()]

solo_static_data= solo_static_data.loc[:,~solo_static_data.columns.duplicated()]
solo_static_data = solo_static_data.drop_duplicates(subset=['PID'], keep='first')

twin_static_data= twin_static_data.loc[:,~twin_static_data.columns.duplicated()]
twin_static_data = twin_static_data.drop_duplicates(subset=['PID'], keep='first')

cervix_length_data= cervix_length_data.loc[:,~cervix_length_data.columns.duplicated()]

# data stats
if dataset_to_process == "solo":
    logger.info(f'单胎静态数据量:,{len(solo_static_data)}')
    logger.info(f'单胎静态病人数量:,{len(solo_static_data["PID"].unique())}')
    logger.info(f'单胎静态数据特征数:,{len(solo_static_data.columns)}')
else:
    logger.info(f'双胎静态数据量:,{len(twin_static_data)}')
    logger.info(f'双胎静态病人数量:,{len(twin_static_data["PID"].unique())}')
    logger.info(f'双胎静态数据特征数:,{len(twin_static_data.columns)}')


# delete the feature whose missing rate >=90%, but for the static data, we will keep the column of stillbirth even if its missing rate is greater than 90%.
labtest_record = labtest_record.loc[:, labtest_record.isna().mean() <= 0.9]
logger.info(f'去重后实验室检查数据量: {len(labtest_record)}')
logger.info(f'去重后实验室检查病人数量: {len(labtest_record["PID"].unique())}')
logger.info(f'去重后实验室检查特征数: {len(labtest_record.columns)}\n')

if dataset_to_process == "solo":
    stillbirth_col = solo_static_data[['死胎死产']]
    solo_static_data_temp = solo_static_data.drop(columns=['死胎死产'])
    solo_static_data_temp = solo_static_data_temp.loc[:, solo_static_data_temp.isna().mean() <= 0.9]
    solo_static_data = pd.concat([solo_static_data_temp, stillbirth_col], axis=1)

    logger.info(f'去重后单胎病历数据量:,{len(solo_static_data)}')
    logger.info(f'去重后单胎病历病人数量:,{len(solo_static_data["PID"].unique())}')
    logger.info(f'去重后单胎病历特征数:,{len(solo_static_data.columns)}')
else: 
    stillbirth_col = twin_static_data[['死胎死产']]
    twin_static_data_temp = twin_static_data.drop(columns=['死胎死产'])
    twin_static_data_temp = twin_static_data_temp.loc[:, twin_static_data_temp.isna().mean() <= 0.9]
    twin_static_data = pd.concat([twin_static_data_temp, stillbirth_col],axis=1)
    
    logger.info(f'去重后双胎病历数据量:,{len(twin_static_data)}')
    logger.info(f'去重后双胎病历病人数量:,{len(twin_static_data["PID"].unique())}')
    logger.info(f'去重后双胎病历特征数:,{len(twin_static_data.columns)}')

cervix_length_data = cervix_length_data.loc[:, cervix_length_data.isna().mean() <= 0.9]

logger.info(f'去重后宫颈长度数据量: {len(cervix_length_data)}')
logger.info(f'去重后宫颈长度病人数量: {len(cervix_length_data["PID"].unique())}')
logger.info(f'去重后宫颈长度特征数: {len(cervix_length_data.columns)}')

# dynamic and static table production

# singleton demographic tab
if dataset_to_process == "solo":
    logger.info("start to produce the singleton demographic table!")
    solo_Demographic_table=solo_static_data
    # delete the data with missing delivery gestational weeks and last menstrual period
    solo_Demographic_table.dropna(subset=['分娩孕周数','末次月经日期'], inplace=True)
    # delete the data whose last menstrual period is later than delivery date
    solo_Demographic_table = solo_Demographic_table[solo_Demographic_table['末次月经日期'] < solo_Demographic_table['分娩日期']]
    # data stats
    logger.info(f'删除报告时间、分娩孕周缺失后的数据量:,{len(solo_Demographic_table)}')
    logger.info(f'删除报告时间、分娩孕周缺失后的病人数量:,{len(solo_Demographic_table["PID"].unique())}')
    logger.info(f'删除报告时间、分娩孕周缺失后的特征数:,{len(solo_Demographic_table.columns)}')


    # calcualte the delivery gestational weeks, delete the abnormal data with delivery gestational weeks less than 0 and the data with delivery gestational weeks less than 28 weeks and greater than 42 weeks.
    solo_Demographic_table['分娩孕周_cal']= (pd.to_datetime(solo_Demographic_table['分娩日期']) - pd.to_datetime(solo_Demographic_table['末次月经日期'])).dt.days / 7
    mask = solo_Demographic_table['分娩孕周_cal'] < 0
    solo_Demographic_table = solo_Demographic_table[~mask]
    logger.info(f'删除分娩孕周小于0后的数据量:,{len(solo_Demographic_table)}')
    logger.info(f'删除分娩孕周小于0后的病人数量:,{len(solo_Demographic_table["PID"].unique())}')
    logger.info(f'删除分娩孕周小于0后的特征数:,{len(solo_Demographic_table.columns)}')
    mask = (solo_Demographic_table['分娩孕周_cal'] < 28) | (solo_Demographic_table['分娩孕周_cal'] > 42)
    solo_Demographic_table = solo_Demographic_table[~mask]
    logger.info(f'删除分娩孕周小于28周及大于42周后的数据量:,{len(solo_Demographic_table)}')
    logger.info(f'删除分娩孕周小于28周及大于42周后的病人数量:,{len(solo_Demographic_table["PID"].unique())}')
    logger.info(f'删除分娩孕周小于28周及大于42周后的特征数:,{len(solo_Demographic_table.columns)}')

    # delete the data with cervical cerclage experience
    solo_Demographic_table = solo_Demographic_table[solo_Demographic_table['宫颈环扎'] == 0]
    # data stats
    logger.info(f'删除有宫颈环扎经历后的数据量:,{len(solo_Demographic_table)}')
    logger.info(f'删除有宫颈环扎经历后的病人数量:,{len(solo_Demographic_table["PID"].unique())}')
    logger.info(f'删除有宫颈环扎经历后的特征数:,{len(solo_Demographic_table.columns)}')


    # delete the data with fetal malformations
    solo_Demographic_table = solo_Demographic_table[solo_Demographic_table['胎儿畸形(不含TRAPs)'] == 0]
    # data stats
    logger.info(f'删除有胎儿畸形后的数据量:,{len(solo_Demographic_table)}')
    logger.info(f'删除有胎儿畸形后的病人数量:,{len(solo_Demographic_table["PID"].unique())}')
    logger.info(f'删除有胎儿畸形后的特征数:,{len(solo_Demographic_table.columns)}')


    # delete the data with intrauterine fetal demise (judged by whether there is a record in the column of stillbirth)
    solo_Demographic_table = solo_Demographic_table[solo_Demographic_table['死胎死产'].isna()]
    # data stats
    logger.info(f'删除出现胎死宫内后的数据量:,{len(solo_Demographic_table)}')
    logger.info(f'删除出现胎死宫内后的病人数量:,{len(solo_Demographic_table["PID"].unique())}')
    logger.info(f'删除出现胎死宫内后的特征数:,{len(solo_Demographic_table.columns)}')


    # delete the data with neonatal death
    solo_Demographic_table.drop(solo_Demographic_table[solo_Demographic_table['新生儿死亡_出院总结提取'] == 1].index, inplace=True)
    # data stats
    logger.info(f'删除新生儿死亡的数据后的数据量:,{len(solo_Demographic_table)}')
    logger.info(f'删除新生儿死亡的数据后的病人数量:,{len(solo_Demographic_table["PID"].unique())}')
    logger.info(f'删除新生儿死亡的数据后的特征数:,{len(solo_Demographic_table.columns)}')


    # Merge columns with the same meaning
    # calculate the age of the pregnant women
    solo_Demographic_table['距出生日期的天数'] = pd.to_numeric(solo_Demographic_table['距出生日期的天数'], errors='coerce')
    solo_Demographic_table['出生日期'] = pd.to_datetime(solo_Demographic_table['出生日期(隐私保护)'])+\
                                            pd.to_timedelta(solo_Demographic_table['距出生日期的天数'], unit='d')
    solo_Demographic_table['孕妇年龄']=pd.to_datetime(solo_Demographic_table['分娩日期'])- solo_Demographic_table['出生日期']
    solo_Demographic_table['孕妇年龄'] = solo_Demographic_table['孕妇年龄'].dt.days / 365


    solo_Demographic_table=solo_Demographic_table[['PID', '分娩日期', '破膜方式', '胎盘娩出日期', '单胎出生体重', '单胎出生身长', '单胎性别',
                                                    '单胎胎儿结局', '脐动脉血气分析PH', '单胎10分钟Apgar评分',
                                                    '产后出血量（mL）', '单胎胎产式英文缩写', '分娩方式', '末次月经日期', '出生日期(隐私保护)',
                                                    '孕妇身高', '孕妇孕前体重',
                                                        '胎膜早破', '先兆早产',
                                                        '1自然临产,0择期剖宫产', '有症状临产',  '个人史_高血压史',
                                                        '个人史_糖尿病史', '个人史_多囊卵巢综合征史', '个人史_妊娠期糖尿病史', '个人史_巨大儿史',
                                                        '个人史_早产史', '个人史_胎膜早破史', '个人史_子宫肌瘤史', '个人史_剖宫产史', '个人史_子痫前期史','子痫前期','慢性高血压伴发子痫前期',
                                                        '个人史_贫血史', '家族史_高血压史', '家族史_糖尿病史', '双胎输血综合征', '选择性胎儿生长受限',
                                                        '妊娠期糖尿病', '孕前糖尿病',
                                                        '妊娠期高血压', '妊娠合并高血压',
                                                        '妊娠合并子宫肌瘤', '妊娠合并子宫腺肌病', '0单胎1双胎3三胎', '多囊卵巢综合征', '肾病综合征',
                                                        '急性肾损伤', '肾盂肾炎',
                                                        '系统性红斑狼疮',
                                                        'sptb_1_1', 'pre_bmi',
                                                        '分娩孕周_cal', '出生日期', '孕妇年龄']]
    # data stats
    logger.info(f'solo_Demographic_table数据量:,{len(solo_Demographic_table)}')
    logger.info(f'solo_Demographic_table病人数量:,{len(solo_Demographic_table["PID"].unique())}')
    logger.info(f'solo_Demographic_table特征数:,{len(solo_Demographic_table.columns)}')

# twin demographic table
if dataset_to_process == "twin" :
    logger.info("now we start to process the twin demographic table!")
    twin_Demographic_table=twin_static_data
    # delete the data missing the gestational weeks and the last menstrual period
    twin_Demographic_table.dropna(subset=['分娩孕周数','末次月经日期'], inplace=True)
    # delete the the data whose last menstrual period is later than delivery date
    twin_Demographic_table = twin_Demographic_table[twin_Demographic_table['末次月经日期'] < twin_Demographic_table['分娩日期']]
    # data stats
    logger.info(f'删除报告时间、分娩孕周缺失后的数据量:,{len(twin_Demographic_table)}')
    logger.info(f'删除报告时间、分娩孕周缺失后的病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'删除报告时间、分娩孕周缺失后的特征数:,{len(twin_Demographic_table.columns)}')

    # calculate the delivery gestational weeks, delete the abnormal data with delivery gestational weeks less than 0 and the data with delivery gestational weeks less than 28 weeks and greater than 42 weeks.
    twin_Demographic_table['分娩孕周_cal']= (pd.to_datetime(twin_Demographic_table['分娩日期']) - pd.to_datetime(twin_Demographic_table['末次月经日期'])).dt.days / 7
    mask = twin_Demographic_table['分娩孕周_cal'] < 0
    twin_Demographic_table = twin_Demographic_table[~mask]
    logger.info(f'删除分娩孕周小于0后的数据量:,{len(twin_Demographic_table)}')
    logger.info(f'删除分娩孕周小于0后的病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'删除分娩孕周小于0后的特征数:,{len(twin_Demographic_table.columns)}')
    mask = (twin_Demographic_table['分娩孕周_cal'] < 28) | (twin_Demographic_table['分娩孕周_cal'] > 42)
    twin_Demographic_table = twin_Demographic_table[~mask]
    logger.info(f'删除分娩孕周小于28周及大于42周后的数据量:,{len(twin_Demographic_table)}')
    logger.info(f'删除分娩孕周小于28周及大于42周后的病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'删除分娩孕周小于28周及大于42周后的特征数:,{len(twin_Demographic_table.columns)}')


    # delete the data having the experience of cervical cerclage
    twin_Demographic_table = twin_Demographic_table[twin_Demographic_table['宫颈环扎'] == 0]
    # data stats
    logger.info(f'删除有宫颈环扎经历后的数据量:,{len(twin_Demographic_table)}')
    logger.info(f'删除有宫颈环扎经历后的病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'删除有宫颈环扎经历后的特征数:,{len(twin_Demographic_table.columns)}')


    # delete the data with the experience of Selective feticide
    index_rm = twin_Demographic_table[twin_Demographic_table["选择性减胎"] == 1].index
    twin_Demographic_table.drop(index_rm, inplace=True)
    # data stats
    logger.info(f'删除有选择性减胎后的数据量:,{len(twin_Demographic_table)}')
    logger.info(f'删除有选择性减胎后的病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'删除有选择性减胎后的特征数:,{len(twin_Demographic_table.columns)}')
    # delete the data with the experience of selective intrauterine growth restriction (SIUGR)
    index_rm = twin_Demographic_table[twin_Demographic_table["选择性胎儿生长受限"] == 1].index
    twin_Demographic_table.drop(index_rm, inplace=True)
    # data stats
    logger.info(f'删除有选择性胎儿生长受限(SIUGR)后的数据量:,{len(twin_Demographic_table)}')
    logger.info(f'删除有选择性胎儿生长受限(SIUGR)后的病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'删除有选择性胎儿生长受限(SIUGR)后的特征数:,{len(twin_Demographic_table.columns)}')
    # delete the data with the experience of TTTS(Twin-to-Twin Transfusion Syndrome)
    index_rm = twin_Demographic_table[twin_Demographic_table["双胎输血综合征"] == 1].index
    twin_Demographic_table.drop(index_rm, inplace=True)
    # data stats
    logger.info(f'删除有TTTS(双胎输血综合征 (Twin-to-Twin Transfusion Syndrome))后的数据量:,{len(twin_Demographic_table)}')
    logger.info(f'删除有TTTS(双胎输血综合征 (Twin-to-Twin Transfusion Syndrome))后的病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'删除有TTTS(双胎输血综合征 (Twin-to-Twin Transfusion Syndrome))后的特征数:,{len(twin_Demographic_table.columns)}')
    # delete the data with the experience of TRAPs(Twin Reversed Arterial Perfusion sequence)
    index_rm = twin_Demographic_table[twin_Demographic_table["双胎反向动脉灌注综合征"] == 1].index
    twin_Demographic_table.drop(index_rm, inplace=True)
    # data stats
    logger.info(f'删除有TRAPs(双胎动脉反向灌注序列(Twin Reversed Arterial Perfusion sequence))经历后的数据量:,{len(twin_Demographic_table)}')
    logger.info(f'删除有TRAPs(双胎动脉反向灌注序列(Twin Reversed Arterial Perfusion sequence))经历后的病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'删除有TRAPs(双胎动脉反向灌注序列(Twin Reversed Arterial Perfusion sequence))经历后的特征数:,{len(twin_Demographic_table.columns)}')
    # delete the data with the experience of TAPS(Twin Anemia Polycythemia Sequence)
    index_rm = twin_Demographic_table[twin_Demographic_table["双胎贫血-红细胞增多序列征"] == 1].index
    twin_Demographic_table.drop(index_rm, inplace=True)
    # data stats
    logger.info(f'删除有TAPS(双胎贫血-红细胞增多序列征(Twin Anemia Polycythemia Sequence))经历后的数据量:,{len(twin_Demographic_table)}')
    logger.info(f'删除有TAPS(双胎贫血-红细胞增多序列征(Twin Anemia Polycythemia Sequence))经历后的病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'删除有TAPS(双胎贫血-红细胞增多序列征(Twin Anemia Polycythemia Sequence))经历后的特征数:,{len(twin_Demographic_table.columns)}')


    # delete the data with fetal malformations
    index_rm = twin_Demographic_table[twin_Demographic_table["胎儿畸形(不含TRAPs)"] == 1].index
    twin_Demographic_table.drop(index_rm, inplace=True)
    # data stats
    logger.info(f'删除有胎儿畸形的孕妇后的数据量:,{len(twin_Demographic_table)}')
    logger.info(f'删除有胎儿畸形的孕妇后的病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'删除有胎儿畸形的孕妇后的特征数:,{len(twin_Demographic_table.columns)}')

    # delete the data with experience of Single-twin fetal growth arrest (Exclude records where the text in the “embryonic arrest” column is “single-twin fetal arrest” or “single-twin embryonic arrest.”)
    index_rm = twin_Demographic_table[twin_Demographic_table["胚胎停育"].isin(['双胎之一胎停育','双胎之一胚胎停育'])].index
    twin_Demographic_table.drop(index_rm, inplace=True)
    # data stats
    logger.info(f'剔除双胎之一胎停育的孕妇后的数据量:,{len(twin_Demographic_table)}')
    logger.info(f'剔除双胎之一胎停育的孕妇后的病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'剔除双胎之一胎停育的孕妇后的特征数:,{len(twin_Demographic_table.columns)}')
    # delete the data with intrauterine fetal demise (judged by whether there is a record in the column of stillbirth)
    index_rm = twin_Demographic_table[twin_Demographic_table["死胎死产"].notnull()].index
    twin_Demographic_table.drop(index_rm, inplace=True)
    # data stats
    logger.info(f'剔除胎死宫内的孕妇后的数据量:,{len(twin_Demographic_table)}')
    logger.info(f'剔除胎死宫内的孕妇后的病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'剔除胎死宫内的孕妇后的特征数:,{len(twin_Demographic_table.columns)}')

    # delete the data with neonatal death
    twin_Demographic_table.drop(twin_Demographic_table[twin_Demographic_table['新生儿死亡_出院总结提取'] == 1].index, inplace=True)
    # data stats
    logger.info(f'删除新生儿死亡的数据后的数据量:,{len(twin_Demographic_table)}')
    logger.info(f'删除新生儿死亡的数据后的病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'删除新生儿死亡的数据后的特征数:,{len(twin_Demographic_table.columns)}')

    # merge the same meaning columns
    # calculate the pregnant womens' ages
    twin_Demographic_table['距出生日期的天数'] = pd.to_numeric(twin_Demographic_table['距出生日期的天数'], errors='coerce')
    twin_Demographic_table['出生日期'] = pd.to_datetime(twin_Demographic_table['出生日期(隐私保护)'])+\
                                            pd.to_timedelta(twin_Demographic_table['距出生日期的天数'], unit='d')
    twin_Demographic_table['孕妇年龄']=pd.to_datetime(twin_Demographic_table['分娩日期'])- twin_Demographic_table['出生日期']
    twin_Demographic_table['孕妇年龄'] = twin_Demographic_table['孕妇年龄'].dt.days / 365


    twin_Demographic_table=twin_Demographic_table[['PID', '分娩日期', '破膜方式', '双胎1出生体重', '双胎2出生体重', '双胎1出生身长', '双胎2出生身长',
                                                            '双胎1脐动脉血气分析PH', '双胎1胎儿结局',
                                                            '双胎2胎儿结局', '分娩方式', '末次月经日期', '出生日期(隐私保护)', '孕妇身高',
                                                            '孕妇孕前体重', '孕期体重增长', '孕前BMI',  '民族0汉族1少数民族', '胎膜早破', '先兆早产',
                                                            '1自然临产,0择期剖宫产', '个人史_高血压史',
                                                            '个人史_糖尿病史',  '个人史_妊娠期糖尿病史',
                                                            '个人史_早产史', '个人史_胎膜早破史', '个人史_子宫肌瘤史', '个人史_剖宫产史','子痫前期','慢性高血压伴发子痫前期',
                                                            '家族史_高血压史', '家族史_糖尿病史', '选择性胎儿生长受限',
                                                            '妊娠期糖尿病', '孕前糖尿病',
                                                            '妊娠期高血压', '妊娠合并高血压',
                                                            '妊娠期高血压疾病',
                                                            '妊娠合并子宫肌瘤', '妊娠合并子宫腺肌病', '0单胎1双胎3三胎', '绒毛膜性', '多囊卵巢综合征',
                                                            '肾病综合征', '急性肾损伤', '肾盂肾炎', '阻塞性睡眠呼吸暂停', '阻塞性睡眠呼吸障碍', '复发性流产史', '系统性红斑狼疮', '抗磷脂抗体综合征',
                                                                '双胎2胎儿适于胎龄儿', 'sga_twin', 'lga_twin', 'sptb_1_1', 'label_a4_3', '分娩孕周_cal',
                                                                '出生日期', '孕妇年龄']]

    # data stats
    logger.info(f'twin_Demographic_table数据量:,{len(twin_Demographic_table)}')
    logger.info(f'twin_Demographic_table病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'twin_Demographic_table特征数:,{len(twin_Demographic_table.columns)}')


# construct the labtest table

# delete the data whose report time and PTID are missing
labtest_record.dropna(subset=['报告时间', 'PID'], inplace=True)
# data stats
logger.info(f'删除报告时间、PTID缺失后的数据量:,{len(labtest_record)}')
logger.info(f'删除报告时间、PTID缺失后的病人数量:,{len(labtest_record["PID"].unique())}')
logger.info(f'删除报告时间、PTID缺失后的特征值数量:,{len(labtest_record.columns)}')


# process cevical length data

# delete the data missing the PID and report time
cervix_length_data.dropna(subset=['PID','报告时间'],inplace=True)
# data stats
logger.info(f'删除PDID和报告时间缺失的记录后的宫颈长度数据量为: {len(cervix_length_data)}')
logger.info(f'删除PDID和报告时间缺失的记录后的宫颈长度孕妇数量为: {len(cervix_length_data["PID"].unique())}')
logger.info(f'删除PDID和报告时间缺失的记录后的宫颈长度特征数量为: {len(cervix_length_data.columns)}\n')


if dataset_to_process == "solo":
    # delete the data not in the singleton demographic table
    solo_labtest_record = labtest_record.loc[labtest_record['PID'].isin(solo_Demographic_table['PID'])]
    logger.info(f'删除不在单胎基本信息表后的实验室检查数据量:,{len(solo_labtest_record)}')
    logger.info(f'删除不在单胎基本信息表后的孕妇数量:,{len(solo_labtest_record["PID"].unique())}')
    logger.info(f'删除不在单胎基本信息表后的特征数量:,{len(solo_labtest_record.columns)}\n')

    # merge the same day data
    solo_labtest_record=solo_labtest_record.groupby(['PID','报告时间'],as_index=False,).mean()
    logger.info(f'合并同一天后的单胎实验室检查数据量:,{len(solo_labtest_record)}')
    logger.info(f'合并同一天后的单胎实验室检查孕妇数量:,{len(solo_labtest_record["PID"].unique())}')
    logger.info(f'合并同一天后的单胎实验室检查特征数量:,{len(solo_labtest_record.columns)}\n')

    # delete the cervical length data not in the singleton demographic table
    solo_cervix_length_data = cervix_length_data.loc[cervix_length_data['PID'].isin(solo_Demographic_table['PID'])]
    logger.info(f'删去不在基本信息表后的单胎宫颈长度数据量:,{len(solo_cervix_length_data)}')
    logger.info(f'删去不在基本信息表后的单胎宫颈长度数据孕妇数量:,{len(solo_cervix_length_data["PID"].unique())}')
    logger.info(f'删去不在基本信息表后的单胎宫颈长度数据特征数量:,{len(solo_cervix_length_data.columns)}\n')

    # merge the same day data
    solo_cervix_length_data = solo_cervix_length_data.groupby(['PID','报告时间'], as_index=False).mean()
    logger.info(f'合并同一天后的宫颈长度数据量:,{len(solo_cervix_length_data)}')
    logger.info(f'合并同一天后的宫颈长度孕妇数量:,{len(solo_cervix_length_data["PID"].unique())}')
    logger.info(f'合并同一天后的宫颈长度特征数量:,{len(solo_cervix_length_data.columns)}')

    # merge all the solo dynamic data
    df_all_dynamic_solo = pd.merge(
        solo_labtest_record,
        solo_cervix_length_data,
        on=['PID','报告时间'],
        how='outer'
    ).sort_values(by=['报告时间'])

    # add real-time age feature
    df_all_dynamic_solo = pd.merge(df_all_dynamic_solo, solo_Demographic_table[['PID','出生日期']], on=['PID'], how='left')
    df_all_dynamic_solo['MRA'] = (pd.to_datetime(df_all_dynamic_solo['报告时间']) - pd.to_datetime(df_all_dynamic_solo['出生日期'])).dt.days / 365
    df_all_dynamic_solo.drop(columns=['出生日期'], inplace=True)

    # drop the data whose real-time age <0
    df_all_dynamic_solo.drop(df_all_dynamic_solo[df_all_dynamic_solo['MRA'] < 0].index, inplace=True)

    # drop some useless features
    df_all_dynamic_solo.drop(columns=['Hct', 'MCHC','MCH','LY_pctn'], inplace=True)

    # data stats
    logger.info(f'合并单胎门诊病历、宫颈长度数据和实验室检查数据后的数据量:,{len(df_all_dynamic_solo)}')
    logger.info(f'合并单胎门诊病历、宫颈长度数据和实验室检查数据后的孕妇数量:,{len(df_all_dynamic_solo["PID"].unique())}')
    logger.info(f'合并单胎门诊病历、宫颈长度数据和实验室检查数据后的特征数量:,{len(df_all_dynamic_solo.columns)}')

elif dataset_to_process == "twin":
    # delete the data not in the twin demographic table
    twin_labtest_record = labtest_record.loc[labtest_record['PID'].isin(twin_Demographic_table['PID'])]
    logger.info(f'删除不在双胎基本信息表后的实验室检查数据量:,{len(twin_labtest_record)}')
    logger.info(f'删除不在双胎基本信息表后的孕妇数量:,{len(twin_labtest_record["PID"].unique())}')
    logger.info(f'删除不在双胎基本信息表后的特征数量:,{len(twin_labtest_record.columns)}\n')

    # merge the same day data
    twin_labtest_record = twin_labtest_record.groupby(['PID','报告时间'], as_index=False).mean()
    logger.info(f'合并同一天后的双胎实验室检查数据量:,{len(twin_labtest_record)}')
    logger.info(f'合并同一天后的双胎实验室检查孕妇数量:,{len(twin_labtest_record["PID"].unique())}')
    logger.info(f'合并同一天后的双胎实验室检查特征数量:,{len(twin_labtest_record.columns)}\n')

    # delete the cervical length data not in the twin demographic table
    twin_cervix_length_data = cervix_length_data.loc[cervix_length_data['PID'].isin(twin_Demographic_table['PID'])]
    logger.info(f'删去不在基本信息表后的双胎宫颈长度数据量:,{len(twin_cervix_length_data)}')
    logger.info(f'删去不在基本信息表后的双胎宫颈长度数据孕妇数量:,{len(twin_cervix_length_data["PID"].unique())}')
    logger.info(f'删去不在基本信息表后的双胎宫颈长度数据特征数量:,{len(twin_cervix_length_data.columns)}\n')

    # merge the same day data
    twin_cervix_length_data = twin_cervix_length_data.groupby(['PID','报告时间'], as_index=False).mean()
    logger.info(f'合并同一天后的宫颈长度数据量:,{len(twin_cervix_length_data)}')
    logger.info(f'合并同一天后的宫颈长度孕妇数量:,{len(twin_cervix_length_data["PID"].unique())}')
    logger.info(f'合并同一天后的宫颈长度特征数量:,{len(twin_cervix_length_data.columns)}')

    # merge all the twin dynamic data
    df_all_dynamic_twin = pd.merge(
        twin_labtest_record,
        twin_cervix_length_data,
        on=['PID','报告时间'],
        how='outer'
    ).sort_values(by=['报告时间'])

    # add real-time age feature
    df_all_dynamic_twin = pd.merge(df_all_dynamic_twin, twin_Demographic_table[['PID','出生日期']], on=['PID'], how='left')
    df_all_dynamic_twin['MRA'] = (pd.to_datetime(df_all_dynamic_twin['报告时间']) - pd.to_datetime(df_all_dynamic_twin['出生日期'])).dt.days / 365
    df_all_dynamic_twin.drop(columns=['出生日期'], inplace=True)

    # drop the data whose real-time age <0
    df_all_dynamic_twin.drop(df_all_dynamic_twin[df_all_dynamic_twin['MRA'] < 0].index, inplace=True)

    # drop some useless features
    df_all_dynamic_twin.drop(columns=['Hct', 'MCHC','MCH','LY','LY_pctn'], inplace=True)

    # data stats
    logger.info(f'合并双胎门诊病历、宫颈长度数据和实验室检查数据后的数据量:,{len(df_all_dynamic_twin)}')
    logger.info(f'合并双胎门诊病历、宫颈长度数据和实验室检查数据后的孕妇数量:,{len(df_all_dynamic_twin["PID"].unique())}')
    logger.info(f'合并双胎门诊病历、宫颈长度数据和实验室检查数据后的特征数量:,{len(df_all_dynamic_twin.columns)}')

# get label info
# static label

# solo
if dataset_to_process == "solo":
    static_label_solo = solo_Demographic_table[['PID', 'sptb_1_1','分娩日期','末次月经日期']].rename(columns={'sptb_1_1': 'label:sptb'})
    static_label_solo.drop(static_label_solo[~static_label_solo['PID'].isin(df_all_dynamic_solo['PID'])].index, inplace=True)
    static_label_solo=static_label_solo.drop_duplicates(subset=['PID'])
    logger.info(f'单胎静态标签数据量:,{len(static_label_solo)}')
    logger.info(f"单胎静态标签病人数量:,{len(static_label_solo['PID'].unique())}")
    logger.info(f'单胎静态标签特征数量:,{len(static_label_solo.columns)}')
else: 
# twin
    static_label_twin = twin_Demographic_table[['PID', 'sptb_1_1','分娩日期','末次月经日期']].rename(columns={'sptb_1_1': 'label:sptb'})
    static_label_twin.drop(static_label_twin[~static_label_twin['PID'].isin(df_all_dynamic_twin['PID'])].index, inplace=True)
    static_label_twin=static_label_twin.drop_duplicates(subset=['PID'])
    # data stats
    logger.info(f'双胎静态标签数据量:,{len(static_label_twin)}')
    logger.info(f"双胎静态标签病人数量:,{len(static_label_twin['PID'].unique())}")
    logger.info(f'双胎静态标签特征数量:,{len(static_label_twin.columns)}')


# process dynamci conflict data, update static data

# if the data has records when the pregnant women still has records after the delivery date， we will cut the data to this point.
# solo 
if dataset_to_process == "solo":
    contradictory_PDID_list_solo = []
    df_all_dynamic_new_solo = pd.DataFrame()
    static_label_solo.set_index('PID', inplace=True)
    for PID, tmp_df in df_all_dynamic_solo.groupby('PID'):
        tmp_df['报告时间'] = pd.to_datetime(tmp_df['报告时间'], errors='coerce')  # Ensure '报告时间' is in datetime format, handle invalid dates
        static_label_solo.loc[PID,'分娩日期']=pd.to_datetime(static_label_solo.loc[PID,'分娩日期'], errors='coerce')  # Ensure reversion_time is in datetime format, handle invalid dates
        tmp_df.dropna(subset=['报告时间'], inplace=True)  # Drop rows with invalid dates
        tmp_df.sort_values(by='报告时间', inplace=True)

        if tmp_df.iloc[-1]['报告时间'] > static_label_solo.loc[PID,'分娩日期']:  # Ensure reversion_time is also in datetime format
            contradictory_PDID_list_solo.append(PID)
            df_all_dynamic_new_solo = pd.concat([df_all_dynamic_new_solo, \
                                                tmp_df[tmp_df['报告时间'] <= static_label_solo.loc[PID,'分娩日期']]], axis=0)#只保留转归时间之前的记录
        else:
            df_all_dynamic_new_solo = pd.concat([df_all_dynamic_new_solo, tmp_df], axis=0)# 其他病人的记录都保留
    df_all_dynamic_solo = df_all_dynamic_new_solo
    solo_Demographic_table=solo_Demographic_table[solo_Demographic_table['PID'].isin(df_all_dynamic_solo['PID'].unique())]

    # update label
    static_label_solo.reset_index(drop=False, inplace=True)
    static_label_solo=static_label_solo[static_label_solo['PID'].isin(df_all_dynamic_solo['PID'].unique())]
    static_label_solo.set_index('PID', inplace=True)

    # data stats
    logger.info(f'清除冲突数据后的单胎record数量:{len(df_all_dynamic_solo)}')
    logger.info(f'清除冲突数据后的单胎feature数量:{len(df_all_dynamic_solo.columns)}')
    logger.info(f'清除冲突数据后的单胎patient数量:{len(set(df_all_dynamic_solo.PID))}\n')
    logger.info(f'单胎静态标签数据量:,{len(solo_Demographic_table)}')
    logger.info(f'单胎静态标签病人数量:,{len(solo_Demographic_table["PID"].unique())}')
    logger.info(f'单胎静态标签特征数量:,{len(solo_Demographic_table.columns)}\n')

else: 
    # twin
    contradictory_PDID_list_twin = []
    df_all_dynamic_new_twin = pd.DataFrame()
    static_label_twin.set_index('PID', inplace=True)
    for PID, tmp_df in df_all_dynamic_twin.groupby('PID'):
        tmp_df['报告时间'] = pd.to_datetime(tmp_df['报告时间'], errors='coerce')  # Ensure '报告时间' is in datetime format, handle invalid dates
        static_label_twin.loc[PID,'分娩日期']=pd.to_datetime(static_label_twin.loc[PID,'分娩日期'], errors='coerce')  # Ensure reversion_time is in datetime format, handle invalid dates
        tmp_df.dropna(subset=['报告时间'], inplace=True)  # Drop rows with invalid dates
        tmp_df.sort_values(by='报告时间', inplace=True)

        if tmp_df.iloc[-1]['报告时间'] > static_label_twin.loc[PID,'分娩日期']:  # Ensure reversion_time is also in datetime format
            contradictory_PDID_list_twin.append(PID)
            df_all_dynamic_new_twin = pd.concat([df_all_dynamic_new_twin,\
                                                    tmp_df[tmp_df['报告时间'] <= static_label_twin.loc[PID,'分娩日期']]], axis=0)#只保留分娩时间之前的记录
        else:
            df_all_dynamic_new_twin = pd.concat([df_all_dynamic_new_twin, tmp_df], axis=0)# 其他病人的记录都保留
    df_all_dynamic_twin = df_all_dynamic_new_twin
    # update static data
    twin_Demographic_table=twin_Demographic_table[twin_Demographic_table['PID'].isin(df_all_dynamic_twin['PID'].unique())]
    static_label_twin.reset_index(drop=False, inplace=True)
    static_label_twin=static_label_twin[static_label_twin['PID'].isin(df_all_dynamic_twin['PID'].unique())]
    static_label_twin.set_index('PID', inplace=True)
    # data stats
    logger.info(f'清除冲突数据后的双胎record数量:{len(df_all_dynamic_twin)}')
    logger.info(f'清除冲突数据后的双胎feature数量:{len(df_all_dynamic_twin.columns)}')
    logger.info(f'清除冲突数据后的双胎patient数量:{len(set(df_all_dynamic_twin.PID))}\n')
    logger.info(f'双胎静态标签数据量:,{len(twin_Demographic_table)}')
    logger.info(f'双胎静态标签病人数量:,{len(twin_Demographic_table["PID"].unique())}')
    logger.info(f'双胎静态标签特征数量:,{len(twin_Demographic_table.columns)}\n')


# 6 data stats

if dataset_to_process == "solo":

    # 6.1 gestational week and age stats
    # 6.1.1 singleton gestational week and age distribution

    # Plot the gestational age distribution.
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(solo_Demographic_table['分娩孕周_cal'], bins=40, edgecolor='black', color='blue', alpha=0.7)
    ax.set_xlabel('Gestational age at delivery (weeks)')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of gestational age at delivery')
    ax.grid(axis='y', alpha=0.75)
    fig.tight_layout()
    save_preprocess_figure(
        fig,
        log_path_solo,
        "gestational_age_distribution",
        "solo_gestational_age_distribution.pdf",
        logger,
    )
    plt.close(fig)

    # calculate the mean value, max value and min value of the gestational week
    mean = solo_Demographic_table['分娩孕周_cal'].mean()
    max_value = solo_Demographic_table['分娩孕周_cal'].max()
    min_value = solo_Demographic_table['分娩孕周_cal'].min()
    std = solo_Demographic_table['分娩孕周_cal'].std()
    logger.info(f"分娩孕周数的最小值: {min_value:.2f}")
    logger.info(f"分娩孕周数的最大值: {max_value:.2f}")
    logger.info(f"分娩孕周数的均值: {mean:.2f}")
    logger.info(f"分娩孕周数的标准差: {std:.2f}")

    # calculate the p-value of gestational week (PTB  vs. TB)
    # gestational week of preterm birth group
    preterm_group = solo_Demographic_table[solo_Demographic_table['sptb_1_1'].str.contains('早产', na=False)]['分娩孕周_cal']
    # gestational week of term birth group
    normal_group = solo_Demographic_table[~solo_Demographic_table['sptb_1_1'].str.contains('早产', na=False)]['分娩孕周_cal']

    # conduct an independent-samples t-test
    t_stat, p_value = stats.ttest_ind(preterm_group, normal_group)
    logger.info(f"\n分娩孕周统计检验结果:")
    logger.info(f"早产组均值: {preterm_group.mean():.2f} ± {preterm_group.std():.2f}")
    logger.info(f"正常分娩组均值: {normal_group.mean():.2f} ± {normal_group.std():.2f}")
    logger.info(f"t统计量: {t_stat:.4f}")
    logger.info(f"P值: {p_value:.6f}")
    if p_value < 0.001:
        logger.info("P < 0.001，差异极其显著")
    elif p_value < 0.01:
        logger.info("P < 0.01，差异非常显著")
    elif p_value < 0.05:
        logger.info("P < 0.05，差异显著")
    else:
        logger.info("P ≥ 0.05，差异不显著")

    # calculate the proportion of gestational week between 28 and 32
    proportion = len(solo_Demographic_table[(solo_Demographic_table['分娩孕周_cal'] >= 28) & (solo_Demographic_table['分娩孕周_cal'] < 32)]) / len(solo_Demographic_table)
    logger.info(f"分娩孕周数在28-32之间的比例: {proportion:.2%},数量为: {len(solo_Demographic_table[(solo_Demographic_table['分娩孕周_cal'] >= 28) & (solo_Demographic_table['分娩孕周_cal'] < 32)])}")
    preterm_28_32 = solo_Demographic_table[
        (solo_Demographic_table['分娩孕周_cal'] >= 28) & 
        (solo_Demographic_table['分娩孕周_cal'] < 32) & 
        (solo_Demographic_table['sptb_1_1'].str.contains('早产', na=False))
    ]
    total_28_32 = solo_Demographic_table[
        (solo_Demographic_table['分娩孕周_cal'] >= 28) & 
        (solo_Demographic_table['分娩孕周_cal'] < 32)
    ]
    logger.info(f"28-32周且为早产的数量: {len(preterm_28_32)}")
    logger.info(f"在28-32周中早产的比例: {len(preterm_28_32)/len(total_28_32):.2%}")
    logger.info(f'28-32周中正常分娩的数量: {len(total_28_32) - len(preterm_28_32)}')
    logger.info(f'28-32周中正常分娩的比例: {(len(total_28_32) - len(preterm_28_32)) / len(total_28_32):.2%}')

    # calculating the proportion of gestational week between 32 and 37
    proportion = len(solo_Demographic_table[(solo_Demographic_table['分娩孕周_cal'] >= 32) & (solo_Demographic_table['分娩孕周_cal'] < 37)]) / len(solo_Demographic_table)
    logger.info(f"分娩孕周数在32-37之间的比例: {proportion:.2%},数量为: {len(solo_Demographic_table[(solo_Demographic_table['分娩孕周_cal'] >= 32) & (solo_Demographic_table['分娩孕周_cal'] < 37)])}")
    preterm_32_37 = solo_Demographic_table[
        (solo_Demographic_table['分娩孕周_cal'] >= 32) & 
        (solo_Demographic_table['分娩孕周_cal'] < 37) & 
        (solo_Demographic_table['sptb_1_1'].str.contains('早产', na=False))
    ]
    total_32_37 = solo_Demographic_table[
        (solo_Demographic_table['分娩孕周_cal'] >= 32) & 
        (solo_Demographic_table['分娩孕周_cal'] < 37)
    ]
    logger.info(f"32-37周且为早产的数量: {len(preterm_32_37)}")
    logger.info(f"在32-37周中早产的比例: {len(preterm_32_37)/len(total_32_37):.2%}")
    logger.info(f'32-37周中正常分娩的数量: {len(total_32_37) - len(preterm_32_37)}')
    logger.info(f'32-37周中正常分娩的比例: {(len(total_32_37) - len(preterm_32_37)) / len(total_32_37):.2%}')

    # calculating the proportion of gestational week in 37 weeks and above
    proportion = len(solo_Demographic_table[solo_Demographic_table['分娩孕周_cal'] >= 37]) / len(solo_Demographic_table)
    logger.info(f"分娩孕周数在37周及以上的比例: {proportion:.2%},数量为: {len(solo_Demographic_table[solo_Demographic_table['分娩孕周_cal'] >= 37])}")
    preterm_37_plus = solo_Demographic_table[
        (solo_Demographic_table['分娩孕周_cal'] >= 37) & 
        (solo_Demographic_table['sptb_1_1'].str.contains('早产', na=False))
    ]
    total_37 = solo_Demographic_table[solo_Demographic_table['分娩孕周_cal'] >= 37]
    logger.info(f">=37周且为早产的数量: {len(preterm_37_plus)}")
    logger.info(f"在>=37周中早产的比例: {len(preterm_37_plus)/len(total_37):.2%}")
    logger.info(f'>=37周中正常分娩的数量: {len(total_37) - len(preterm_37_plus)}')
    logger.info(f'>=37周中正常分娩的比例: {(len(total_37) - len(preterm_37_plus)) / len(total_37):.2%}')


    # Plot the maternal age distribution.
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(solo_Demographic_table['孕妇年龄'], bins=40, edgecolor='black', color='blue', alpha=0.7)
    ax.set_xlabel('Maternal age (years)')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of maternal age')
    ax.grid(axis='y', alpha=0.75)
    fig.tight_layout()
    save_preprocess_figure(
        fig,
        log_path_solo,
        "maternal_age_distribution",
        "solo_maternal_age_distribution.pdf",
        logger,
    )
    plt.close(fig)
    # calculate the mean value, max value and min value of the ages
    mean = solo_Demographic_table['孕妇年龄'].mean()
    max_value = solo_Demographic_table['孕妇年龄'].max()
    min_value = solo_Demographic_table['孕妇年龄'].min()
    std = solo_Demographic_table['孕妇年龄'].std()
    logger.info(f"孕妇年龄的最小值: {min_value:.2f}")
    logger.info(f"孕妇年龄的最大值: {max_value:.2f}")
    logger.info(f"孕妇年龄的均值: {mean:.2f}")
    logger.info(f"孕妇年龄的标准差: {std:.2f}")

    logger.info("📋 使用通用函数重新计算年龄比较:")
    age_results = robust_ttest(
        data=solo_Demographic_table,
        group_col='sptb_1_1',
        value_col='孕妇年龄',
        group1_condition='早产',  # 包含'早产'的为组1
        logger = logger
    )

    if "error" not in age_results:
        logger.info(f"✅ 年龄比较成功完成，P值 = {age_results['p_value']:.6f}")
    else:
        logger.info(f"❌ 年龄比较失败: {age_results['error']}")

    # calculate the proportions of the ages which is between 0-28
    logger.info(f'病人总数: {len(solo_Demographic_table)}')
    proportion = len(solo_Demographic_table[solo_Demographic_table['孕妇年龄'] < 20]) / len(solo_Demographic_table)
    logger.info(f"年龄<20的比例: {proportion:.2%},数量为: {len(solo_Demographic_table[solo_Demographic_table['孕妇年龄'] < 20])}")
    preterm_20 = solo_Demographic_table[
        (solo_Demographic_table['孕妇年龄'] < 20)&
        (solo_Demographic_table['sptb_1_1'].str.contains('早产', na=False))
    ]
    total_20 = solo_Demographic_table[
        (solo_Demographic_table['孕妇年龄'] < 20)
    ]
    logger.info(f"年龄<20且为早产的数量: {len(preterm_20)}")
    logger.info(f"在年龄<20中早产的比例: {len(preterm_20)/len(total_20):.2%}")
    logger.info(f'年龄<20中正常分娩的数量: {len(total_20) - len(preterm_20)}')
    logger.info(f'年龄<20中正常分娩的比例: {(len(total_20) - len(preterm_20)) / len(total_20):.2%}')

    # calculate the proportion of the pregnant women's ages which is between 20-30
    proportion = len(solo_Demographic_table[(solo_Demographic_table['孕妇年龄'] >= 20) & (solo_Demographic_table['孕妇年龄'] < 30)]) / len(solo_Demographic_table)
    logger.info(f"年龄在20-30之间的比例: {proportion:.2%},数量为: {len(solo_Demographic_table[(solo_Demographic_table['孕妇年龄'] >= 20) & (solo_Demographic_table['孕妇年龄'] < 30)])}")
    preterm_20_30 = solo_Demographic_table[
        (solo_Demographic_table['孕妇年龄'] >= 20) & 
        (solo_Demographic_table['孕妇年龄'] < 30) & 
        (solo_Demographic_table['sptb_1_1'].str.contains('早产', na=False))
    ]
    total_20_30 = solo_Demographic_table[
        (solo_Demographic_table['孕妇年龄'] >= 20) & 
        (solo_Demographic_table['孕妇年龄'] < 30)
    ]
    logger.info(f"年龄20-30且为早产的数量: {len(preterm_20_30)}")
    logger.info(f"在年龄20-30中早产的比例: {len(preterm_20_30)/len(total_20_30):.2%}")
    logger.info(f'年龄20-30中正常分娩的数量: {len(total_20_30) - len(preterm_20_30)}')
    logger.info(f'年龄20-30中正常分娩的比例: {(len(total_20_30) - len(preterm_20_30)) / len(total_20_30):.2%}')

    # calculate the proportion of the pregnant women's ages which is between 30-40
    proportion = len(solo_Demographic_table[(solo_Demographic_table['孕妇年龄'] >= 30) & (solo_Demographic_table['孕妇年龄'] < 40)]) / len(solo_Demographic_table)
    logger.info(f"年龄30-40之间的比例: {proportion:.2%},数量为: {len(solo_Demographic_table[(solo_Demographic_table['孕妇年龄'] >= 30) & (solo_Demographic_table['孕妇年龄'] <= 40)])}")
    preterm_30_40 = solo_Demographic_table[
        (solo_Demographic_table['孕妇年龄'] >= 30) & 
        (solo_Demographic_table['孕妇年龄'] < 40) & 
        (solo_Demographic_table['sptb_1_1'].str.contains('早产', na=False))
    ]
    total_30_40 = solo_Demographic_table[
        (solo_Demographic_table['孕妇年龄'] >= 30) & 
        (solo_Demographic_table['孕妇年龄'] < 40)
    ]
    logger.info(f"年龄30-40且为早产的数量: {len(preterm_30_40)}")
    logger.info(f"在年龄30-40中早产的比例: {len(preterm_30_40)/len(total_30_40):.2%}")
    logger.info(f'年龄30-40中正常分娩的数量: {len(total_30_40) - len(preterm_30_40)}')
    logger.info(f'年龄30-40中正常分娩的比例: {(len(total_30_40) - len(preterm_30_40)) / len(total_30_40):.2%}')

    # calculate the proportion of the pregnant women's ages which is >= 40
    proportion = len(solo_Demographic_table[solo_Demographic_table['孕妇年龄'] >= 40 ]) / len(solo_Demographic_table)
    logger.info(f"年龄>=40的比例: {proportion:.2%},数量为: {len(solo_Demographic_table[solo_Demographic_table['孕妇年龄'] >= 40])}")
    preterm_40 = solo_Demographic_table[
        (solo_Demographic_table['孕妇年龄'] >= 40) & 
        (solo_Demographic_table['sptb_1_1'].str.contains('早产', na=False))
    ]
    total_40 = solo_Demographic_table[solo_Demographic_table['孕妇年龄'] >= 40]
    logger.info(f"年龄>=40且为早产的数量: {len(preterm_40)}")
    logger.info(f"在年龄>=40中早产的比例: {len(preterm_40)/len(total_40):.2%}")
    logger.info(f'>=40周中正常分娩的数量: {len(total_40) - len(preterm_40)}')
    logger.info(f'>=40周中正常分娩的比例: {(len(total_40) - len(preterm_40)) / len(total_40):.2%}')

if dataset_to_process == "twin":
    # 6.1.2 twin gestational week and age distribution

    # Plot the gestational age distribution.
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(twin_Demographic_table['分娩孕周_cal'], bins=40, edgecolor='black', color='blue', alpha=0.7)
    ax.set_xlabel('Gestational age at delivery (weeks)')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of gestational age at delivery')
    ax.grid(axis='y', alpha=0.75)
    fig.tight_layout()
    save_preprocess_figure(
        fig,
        log_path_twin,
        "gestational_age_distribution",
        "twin_gestational_age_distribution.pdf",
        logger,
    )
    plt.close(fig)

    # calculate the mean value, max value and min value of the gestational week
    mean = twin_Demographic_table['分娩孕周_cal'].mean()
    max_value = twin_Demographic_table['分娩孕周_cal'].max()
    min_value = twin_Demographic_table['分娩孕周_cal'].min()
    std = twin_Demographic_table['分娩孕周_cal'].std()
    logger.info(f"分娩孕周数的最小值: {min_value:.2f}")
    logger.info(f"分娩孕周数的最大值: {max_value:.2f}")
    logger.info(f"分娩孕周数的均值: {mean:.2f}")
    logger.info(f"分娩孕周数的标准差: {std:.2f}")

    # calculate the p-value of gestational week (PTB  vs. TB)

    # gestational week of preterm birth group
    preterm_group = twin_Demographic_table[twin_Demographic_table['sptb_1_1'].str.contains('早产', na=False)]['分娩孕周_cal']
    # gestational week of term birth group
    normal_group = twin_Demographic_table[~twin_Demographic_table['sptb_1_1'].str.contains('早产', na=False)]['分娩孕周_cal']

    # conduct an independent-samples t-test
    t_stat, p_value = stats.ttest_ind(preterm_group, normal_group)
    logger.info(f"\n分娩孕周统计检验结果:")
    logger.info(f"早产组均值: {preterm_group.mean():.2f} ± {preterm_group.std():.2f}")
    logger.info(f"正常分娩组均值: {normal_group.mean():.2f} ± {normal_group.std():.2f}")
    logger.info(f"t统计量: {t_stat:.4f}")
    logger.info(f"P值: {p_value:.6f}")
    if p_value < 0.001:
        logger.info("P < 0.001，差异极其显著")
    elif p_value < 0.01:
        logger.info("P < 0.01，差异非常显著")
    elif p_value < 0.05:
        logger.info("P < 0.05，差异显著")
    else:
        logger.info("P ≥ 0.05，差异不显著")

    # calculate the proportion of gestational week between 28 and 32
    proportion = len(twin_Demographic_table[(twin_Demographic_table['分娩孕周_cal'] >= 28) & (twin_Demographic_table['分娩孕周_cal'] < 32)]) / len(twin_Demographic_table)
    logger.info(f"分娩孕周数在28-32之间的比例: {proportion:.2%},数量为: {len(twin_Demographic_table[(twin_Demographic_table['分娩孕周_cal'] >= 28) & (twin_Demographic_table['分娩孕周_cal'] < 32)])}")
    preterm_28_32 = twin_Demographic_table[
        (twin_Demographic_table['分娩孕周_cal'] >= 28) & 
        (twin_Demographic_table['分娩孕周_cal'] < 32) & 
        (twin_Demographic_table['sptb_1_1'].str.contains('早产', na=False))
    ]
    total_28_32 = twin_Demographic_table[
        (twin_Demographic_table['分娩孕周_cal'] >= 28) & 
        (twin_Demographic_table['分娩孕周_cal'] < 32)
    ]
    logger.info(f"28-32周且为早产的数量: {len(preterm_28_32)}")
    logger.info(f"在28-32周中早产的比例: {len(preterm_28_32)/len(total_28_32):.2%}")
    logger.info(f'28-32周中正常分娩的数量: {len(total_28_32) - len(preterm_28_32)}')
    logger.info(f'28-32周中正常分娩的比例: {(len(total_28_32) - len(preterm_28_32)) / len(total_28_32):.2%}')

    # calculating the proportion of gestational week between 32 and 37
    proportion = len(twin_Demographic_table[(twin_Demographic_table['分娩孕周_cal'] >= 32) & (twin_Demographic_table['分娩孕周_cal'] < 37)]) / len(twin_Demographic_table)
    logger.info(f"分娩孕周数在32-37之间的比例: {proportion:.2%},数量为: {len(twin_Demographic_table[(twin_Demographic_table['分娩孕周_cal'] >= 32) & (twin_Demographic_table['分娩孕周_cal'] < 37)])}")
    preterm_32_37 = twin_Demographic_table[
        (twin_Demographic_table['分娩孕周_cal'] >= 32) & 
        (twin_Demographic_table['分娩孕周_cal'] < 37) & 
        (twin_Demographic_table['sptb_1_1'].str.contains('早产', na=False))
    ]
    total_32_37 = twin_Demographic_table[
        (twin_Demographic_table['分娩孕周_cal'] >= 32) & 
        (twin_Demographic_table['分娩孕周_cal'] < 37)
    ]
    logger.info(f"32-37周且为早产的数量: {len(preterm_32_37)}")
    logger.info(f"在32-37周中早产的比例: {len(preterm_32_37)/len(total_32_37):.2%}")
    logger.info(f'32-37周中正常分娩的数量: {len(total_32_37) - len(preterm_32_37)}')
    logger.info(f'32-37周中正常分娩的比例: {(len(total_32_37) - len(preterm_32_37)) / len(total_32_37):.2%}')

    # calculating the proportion of gestational week in 37 weeks and above
    proportion = len(twin_Demographic_table[twin_Demographic_table['分娩孕周_cal'] >= 37]) / len(twin_Demographic_table)
    logger.info(f"分娩孕周数在37周及以上的比例: {proportion:.2%},数量为: {len(twin_Demographic_table[twin_Demographic_table['分娩孕周_cal'] >= 37])}")
    preterm_37_plus = twin_Demographic_table[
        (twin_Demographic_table['分娩孕周_cal'] >= 37) & 
        (twin_Demographic_table['sptb_1_1'].str.contains('早产', na=False))
    ]
    total_37 = twin_Demographic_table[twin_Demographic_table['分娩孕周_cal'] >= 37]
    logger.info(f">=37周且为早产的数量: {len(preterm_37_plus)}")
    logger.info(f"在>=37周中早产的比例: {len(preterm_37_plus)/len(total_37):.2%}")
    logger.info(f'>=37周中正常分娩的数量: {len(total_37) - len(preterm_37_plus)}')
    logger.info(f'>=37周中正常分娩的比例: {(len(total_37) - len(preterm_37_plus)) / len(total_37):.2%}')

    # Plot the maternal age distribution.
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(twin_Demographic_table['孕妇年龄'], bins=40, edgecolor='black', color='blue', alpha=0.7)
    ax.set_xlabel('Maternal age (years)')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of maternal age')
    ax.grid(axis='y', alpha=0.75)
    fig.tight_layout()
    save_preprocess_figure(
        fig,
        log_path_twin,
        "maternal_age_distribution",
        "twin_maternal_age_distribution.pdf",
        logger,
    )
    plt.close(fig)

    # calculate the mean value, max value and min value of the ages
    mean = twin_Demographic_table['孕妇年龄'].mean()
    max_value = twin_Demographic_table['孕妇年龄'].max()
    min_value = twin_Demographic_table['孕妇年龄'].min()
    std = twin_Demographic_table['孕妇年龄'].std()
    logger.info(f"孕妇年龄的最小值: {min_value:.2f}")
    logger.info(f"孕妇年龄的最大值: {max_value:.2f}")
    logger.info(f"孕妇年龄的均值: {mean:.2f}")
    logger.info(f"孕妇年龄的标准差: {std:.2f}")

    logger.info("📋 使用通用函数重新计算年龄比较:")
    age_results = robust_ttest(
        data=twin_Demographic_table,
        group_col='sptb_1_1',
        value_col='孕妇年龄',
        group1_condition='早产',  # 包含'早产'的为组1
        logger = logger
    )

    if "error" not in age_results:
        logger.info(f"✅ 年龄比较成功完成，P值 = {age_results['p_value']:.6f}")
    else:
        logger.info(f"❌ 年龄比较失败: {age_results['error']}")

    # calculate the proportions of the ages which is between 0-28
    logger.info(f'病人总数: {len(twin_Demographic_table)}')
    proportion = len(twin_Demographic_table[twin_Demographic_table['孕妇年龄'] < 20]) / len(twin_Demographic_table)
    logger.info(f"年龄<20的比例: {proportion:.2%},数量为: {len(twin_Demographic_table[twin_Demographic_table['孕妇年龄'] < 20])}")
    preterm_20 = twin_Demographic_table[
        (twin_Demographic_table['孕妇年龄'] < 20) & 
        (twin_Demographic_table['sptb_1_1'].str.contains('早产', na=False))
    ]
    total_20 = twin_Demographic_table[
        (twin_Demographic_table['孕妇年龄'] < 20)
    ]
    logger.info(f"年龄<20且为早产的数量: {len(preterm_20)}")
    logger.info(f"在年龄<20中早产的比例: {len(preterm_20)/len(total_20):.2%}")
    logger.info(f'年龄<20中正常分娩的数量: {len(total_20) - len(preterm_20)}')
    logger.info(f'年龄<20中正常分娩的比例: {(len(total_20) - len(preterm_20)) / len(total_20):.2%}')

    # calculate the proportion of the pregnant women's ages which is between 20-30
    proportion = len(twin_Demographic_table[(twin_Demographic_table['孕妇年龄'] >= 20) & (twin_Demographic_table['孕妇年龄'] < 30)]) / len(twin_Demographic_table)
    logger.info(f"年龄在20-30之间的比例: {proportion:.2%},数量为: {len(twin_Demographic_table[(twin_Demographic_table['孕妇年龄'] >= 20) & (twin_Demographic_table['孕妇年龄'] < 30)])}")
    preterm_20_30 = twin_Demographic_table[
        (twin_Demographic_table['孕妇年龄'] >= 20) & 
        (twin_Demographic_table['孕妇年龄'] < 30) & 
        (twin_Demographic_table['sptb_1_1'].str.contains('早产', na=False))
    ]
    total_20_30 = twin_Demographic_table[
        (twin_Demographic_table['孕妇年龄'] >= 20) & 
        (twin_Demographic_table['孕妇年龄'] < 30)
    ]
    logger.info(f"年龄20-30且为早产的数量: {len(preterm_20_30)}")
    logger.info(f"在年龄20-30中早产的比例: {len(preterm_20_30)/len(total_20_30):.2%}")
    logger.info(f'年龄20-30中正常分娩的数量: {len(total_20_30) - len(preterm_20_30)}')
    logger.info(f'年龄20-30中正常分娩的比例: {(len(total_20_30) - len(preterm_20_30)) / len(total_20_30):.2%}')

    # calculate the proportion of the pregnant women's ages which is between 30-40
    proportion = len(twin_Demographic_table[(twin_Demographic_table['孕妇年龄'] >= 30) & (twin_Demographic_table['孕妇年龄'] < 40)]) / len(twin_Demographic_table)
    logger.info(f"年龄30-40之间的比例: {proportion:.2%},数量为: {len(twin_Demographic_table[(twin_Demographic_table['孕妇年龄'] >= 30) & (twin_Demographic_table['孕妇年龄'] <= 40)])}")
    preterm_30_40 = twin_Demographic_table[
        (twin_Demographic_table['孕妇年龄'] >= 30) & 
        (twin_Demographic_table['孕妇年龄'] < 40) & 
        (twin_Demographic_table['sptb_1_1'].str.contains('早产', na=False))
    ]
    total_30_40 = twin_Demographic_table[
        (twin_Demographic_table['孕妇年龄'] >= 30) & 
        (twin_Demographic_table['孕妇年龄'] < 40)
    ]
    logger.info(f"年龄30-40且为早产的数量: {len(preterm_30_40)}")
    logger.info(f"在年龄30-40中早产的比例: {len(preterm_30_40)/len(total_30_40):.2%}")
    logger.info(f'年龄30-40中正常分娩的数量: {len(total_30_40) - len(preterm_30_40)}')
    logger.info(f'年龄30-40中正常分娩的比例: {(len(total_30_40) - len(preterm_30_40)) / len(total_30_40):.2%}')

    # calculate the proportion of the pregnant women's ages which is >= 40
    proportion = len(twin_Demographic_table[twin_Demographic_table['孕妇年龄'] >= 40 ]) / len(twin_Demographic_table)
    logger.info(f"年龄>=40的比例: {proportion:.2%},数量为: {len(twin_Demographic_table[twin_Demographic_table['孕妇年龄'] >= 40])}")
    preterm_40 = twin_Demographic_table[
        (twin_Demographic_table['孕妇年龄'] >= 40) & 
        (twin_Demographic_table['sptb_1_1'].str.contains('早产', na=False))
    ]
    total_40 = twin_Demographic_table[twin_Demographic_table['孕妇年龄'] >= 40]
    logger.info(f"年龄>=40且为早产的数量: {len(preterm_40)}")
    logger.info(f"在年龄>=40中早产的比例: {len(preterm_40)/len(total_40):.2%}")
    logger.info(f'>=40周中正常分娩的数量: {len(total_40) - len(preterm_40)}')
    logger.info(f'>=40周中正常分娩的比例: {(len(total_40) - len(preterm_40)) / len(total_40):.2%}')


# solo dynamic follow-up record statistics

if dataset_to_process == "solo":
    preterm_pids = solo_Demographic_table[solo_Demographic_table['sptb_1_1'].str.contains('早产', na=False)]['PID']
    preterm_dynamic = df_all_dynamic_solo[df_all_dynamic_solo['PID'].isin(preterm_pids)]
    logger.info(f'随访记录总数量为: {len(df_all_dynamic_solo)}')
    logger.info(f'早产病人随访数据数量: {len(preterm_dynamic)},所占比例为: {len(preterm_dynamic) / len(df_all_dynamic_solo):.2%}')
    logger.info(f'正常分娩病人随访数据数量: {len(df_all_dynamic_solo) - len(preterm_dynamic)},所占比例为: {(len(df_all_dynamic_solo) - len(preterm_dynamic)) / len(df_all_dynamic_solo):.2%}')


# twin dynamic follow-up record statistics
if dataset_to_process == "twin":
    preterm_pids = twin_Demographic_table[twin_Demographic_table['sptb_1_1'].str.contains('早产', na=False)]['PID']
    preterm_dynamic = df_all_dynamic_twin[df_all_dynamic_twin['PID'].isin(preterm_pids)]
    logger.info(f'随访记录总数量为: {len(df_all_dynamic_twin)}')
    logger.info(f'早产病人随访数据数量: {len(preterm_dynamic)},所占比例为: {len(preterm_dynamic) / len(df_all_dynamic_twin):.2%}')
    logger.info(f'正常分娩病人随访数据数量: {len(df_all_dynamic_twin) - len(preterm_dynamic)},所占比例为: {(len(df_all_dynamic_twin) - len(preterm_dynamic)) / len(df_all_dynamic_twin):.2%}')


# solo height and weight statistics

if dataset_to_process == "solo":
    ## calculate the mean, standard deviation and P value of height and weight of preterm birth patients in singleton
    ## calculate the mean, standard deviation and P value of height and weight of term birth patients in singleton

    # merge the data to get height and weight information
    df_height_weight = pd.merge(df_all_dynamic_solo[['PID', ]].drop_duplicates(), 
                            solo_Demographic_table[['PID', '孕妇身高', '孕妇孕前体重','sptb_1_1']], 
                            on='PID', how='left')

    # drop the rows with missing values in height and weight columns
    df_height_weight_clean = df_height_weight.dropna(subset=['孕妇身高', '孕妇孕前体重'])

    # define the preterm and term birth groups
    preterm_group = df_height_weight_clean[df_height_weight_clean['sptb_1_1'].str.contains('早产', na=False)]
    normal_group = df_height_weight_clean[~df_height_weight_clean['sptb_1_1'].str.contains('早产', na=False)]

    logger.info("=== 单胎身高体重统计分析 ===")
    logger.info(f"数据清洗后总样本数: {len(df_height_weight_clean)}")
    logger.info(f"早产组样本数: {len(preterm_group)} ({len(preterm_group)/len(df_height_weight_clean)*100:.2f}%)")
    logger.info(f"正常分娩组样本数: {len(normal_group)} ({len(normal_group)/len(df_height_weight_clean)*100:.2f}%)")
    logger.info("\n" + "="*70)

    # =========================== overall stats ===========================
    logger.info("\n【总体统计信息】")
    logger.info("\n孕妇身高总体分布:")
    height_overall = df_height_weight_clean['孕妇身高'].dropna()
    logger.info(f"  总样本数: {len(height_overall)}")
    logger.info(f"  平均值: {height_overall.mean():.2f} cm")
    logger.info(f"  标准差: {height_overall.std():.2f} cm")
    logger.info(f"  中位数: {height_overall.median():.2f} cm")
    logger.info(f"  最小值: {height_overall.min():.2f} cm")
    logger.info(f"  最大值: {height_overall.max():.2f} cm")
    logger.info(f"  25%分位数: {height_overall.quantile(0.25):.2f} cm")
    logger.info(f"  75%分位数: {height_overall.quantile(0.75):.2f} cm")

    logger.info("\n孕妇孕前体重总体分布:")
    weight_overall = df_height_weight_clean['孕妇孕前体重'].dropna()
    logger.info(f"  总样本数: {len(weight_overall)}")
    logger.info(f"  平均值: {weight_overall.mean():.2f} kg")
    logger.info(f"  标准差: {weight_overall.std():.2f} kg")
    logger.info(f"  中位数: {weight_overall.median():.2f} kg")
    logger.info(f"  最小值: {weight_overall.min():.2f} kg")
    logger.info(f"  最大值: {weight_overall.max():.2f} kg")
    logger.info(f"  25%分位数: {weight_overall.quantile(0.25):.2f} kg")
    logger.info(f"  75%分位数: {weight_overall.quantile(0.75):.2f} kg")

    logger.info("\n" + "="*70)

    # =========================== subgroup detailed stats ===========================
    logger.info("\n【分组详细统计分析】")

    # height stats
    logger.info("\n1. 孕妇身高统计:")
    logger.info("早产组:")
    preterm_height = preterm_group['孕妇身高'].dropna()
    logger.info(f"  样本数: {len(preterm_height)}")
    logger.info(f"  平均值: {preterm_height.mean():.2f} cm")
    logger.info(f"  标准差: {preterm_height.std():.2f} cm")
    logger.info(f"  中位数: {preterm_height.median():.2f} cm")
    logger.info(f"  最小值: {preterm_height.min():.2f} cm")
    logger.info(f"  最大值: {preterm_height.max():.2f} cm")
    logger.info(f"  25%分位数: {preterm_height.quantile(0.25):.2f} cm")
    logger.info(f"  75%分位数: {preterm_height.quantile(0.75):.2f} cm")

    logger.info("\n正常分娩组:")
    normal_height = normal_group['孕妇身高'].dropna()
    logger.info(f"  样本数: {len(normal_height)}")
    logger.info(f"  平均值: {normal_height.mean():.2f} cm")
    logger.info(f"  标准差: {normal_height.std():.2f} cm")
    logger.info(f"  中位数: {normal_height.median():.2f} cm")
    logger.info(f"  最小值: {normal_height.min():.2f} cm")
    logger.info(f"  最大值: {normal_height.max():.2f} cm")
    logger.info(f"  25%分位数: {normal_height.quantile(0.25):.2f} cm")
    logger.info(f"  75%分位数: {normal_height.quantile(0.75):.2f} cm")

    # height t-test
    height_tstat, height_pvalue = stats.ttest_ind(preterm_height, normal_height)
    logger.info(f"\n身高组间比较 t-test: t={height_tstat:.4f}, p={height_pvalue:.4f}")
    logger.info(f"身高差异{'显著' if height_pvalue < 0.05 else '不显著'} (p{'<0.05' if height_pvalue < 0.05 else '≥0.05'})")

    # calculate effect size (Cohen's d)
    pooled_std = np.sqrt(((len(preterm_height)-1)*preterm_height.std()**2 + (len(normal_height)-1)*normal_height.std()**2) / (len(preterm_height) + len(normal_height) - 2))
    cohens_d_height = (preterm_height.mean() - normal_height.mean()) / pooled_std
    logger.info(f"效应量 (Cohen's d): {cohens_d_height:.4f}")

    logger.info("\n" + "-"*50)

    # weight stats
    logger.info("\n2. 孕妇孕前体重统计:")
    logger.info("早产组:")
    preterm_weight = preterm_group['孕妇孕前体重'].dropna()
    logger.info(f"  样本数: {len(preterm_weight)}")
    logger.info(f"  平均值: {preterm_weight.mean():.2f} kg")
    logger.info(f"  标准差: {preterm_weight.std():.2f} kg")
    logger.info(f"  中位数: {preterm_weight.median():.2f} kg")
    logger.info(f"  最小值: {preterm_weight.min():.2f} kg")
    logger.info(f"  最大值: {preterm_weight.max():.2f} kg")
    logger.info(f"  25%分位数: {preterm_weight.quantile(0.25):.2f} kg")
    logger.info(f"  75%分位数: {preterm_weight.quantile(0.75):.2f} kg")

    logger.info("\n正常分娩组:")
    normal_weight = normal_group['孕妇孕前体重'].dropna()
    logger.info(f"  样本数: {len(normal_weight)}")
    logger.info(f"  平均值: {normal_weight.mean():.2f} kg")
    logger.info(f"  标准差: {normal_weight.std():.2f} kg")
    logger.info(f"  中位数: {normal_weight.median():.2f} kg")
    logger.info(f"  最小值: {normal_weight.min():.2f} kg")
    logger.info(f"  最大值: {normal_weight.max():.2f} kg")
    logger.info(f"  25%分位数: {normal_weight.quantile(0.25):.2f} kg")
    logger.info(f"  75%分位数: {normal_weight.quantile(0.75):.2f} kg")

    # weight t-test
    weight_tstat, weight_pvalue = stats.ttest_ind(preterm_weight, normal_weight)
    logger.info(f"\n体重组间比较 t-test: t={weight_tstat:.4f}, p={weight_pvalue:.4f}")
    logger.info(f"体重差异{'显著' if weight_pvalue < 0.05 else '不显著'} (p{'<0.05' if weight_pvalue < 0.05 else '≥0.05'})")

    # calculate effect size (Cohen's d)
    pooled_std_weight = np.sqrt(((len(preterm_weight)-1)*preterm_weight.std()**2 + (len(normal_weight)-1)*normal_weight.std()**2) / (len(preterm_weight) + len(normal_weight) - 2))
    cohens_d_weight = (preterm_weight.mean() - normal_weight.mean()) / pooled_std_weight
    logger.info(f"效应量 (Cohen's d): {cohens_d_weight:.4f}")

    logger.info("\n" + "="*70)

    # =========================== data visualization ===========================
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

    # height box plot
    ax1.boxplot([preterm_height, normal_height],
            tick_labels=['Preterm birth', 'Term delivery'])
    ax1.set_title(f'Maternal height by delivery group\n(p={height_pvalue:.4f}, Cohen\'s d={cohens_d_height:.3f})')
    ax1.set_ylabel('Height (cm)')
    ax1.grid(True, alpha=0.3)

    # weight box plot
    ax2.boxplot([preterm_weight, normal_weight],
            tick_labels=['Preterm birth', 'Term delivery'])
    ax2.set_title(f'Pre-pregnancy weight by delivery group\n(p={weight_pvalue:.4f}, Cohen\'s d={cohens_d_weight:.3f})')
    ax2.set_ylabel('Pre-pregnancy weight (kg)')
    ax2.grid(True, alpha=0.3)

    # height histogram
    ax3.hist([preterm_height, normal_height], bins=30, alpha=0.7,
            label=['Preterm birth', 'Term delivery'], color=['red', 'blue'])
    ax3.set_xlabel('Height (cm)')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Maternal height distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # weight histogram
    ax4.hist([preterm_weight, normal_weight], bins=30, alpha=0.7,
            label=['Preterm birth', 'Term delivery'], color=['red', 'blue'])
    ax4.set_xlabel('Pre-pregnancy weight (kg)')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Pre-pregnancy weight distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    fig.tight_layout()
    save_preprocess_figure(
        fig,
        log_path_solo,
        "height_weight_stats",
        "solo_height_weight_stats.pdf",
        logger,
    )
    plt.close(fig)

    # =========================== comprehensive stats table ===========================
    logger.info("\n【综合统计表格】")

    # create a detailed stats table
    comprehensive_stats = pd.DataFrame({
        '指标': ['孕妇身高(cm)', '孕妇孕前体重(kg)'],
        '总体_样本数': [len(height_overall), len(weight_overall)],
        '总体_均值±标准差': [f"{height_overall.mean():.2f}±{height_overall.std():.2f}",
                        f"{weight_overall.mean():.2f}±{weight_overall.std():.2f}"],
        '总体_中位数(Q1-Q3)': [f"{height_overall.median():.2f}({height_overall.quantile(0.25):.2f}-{height_overall.quantile(0.75):.2f})",
                            f"{weight_overall.median():.2f}({weight_overall.quantile(0.25):.2f}-{weight_overall.quantile(0.75):.2f})"],
        '总体_范围(最小-最大)': [f"{height_overall.min():.2f}-{height_overall.max():.2f}",
                            f"{weight_overall.min():.2f}-{weight_overall.max():.2f}"],
        '早产组_样本数': [len(preterm_height), len(preterm_weight)],
        '早产组_均值±标准差': [f"{preterm_height.mean():.2f}±{preterm_height.std():.2f}",
                        f"{preterm_weight.mean():.2f}±{preterm_weight.std():.2f}"],
        '正常组_样本数': [len(normal_height), len(normal_weight)],
        '正常组_均值±标准差': [f"{normal_height.mean():.2f}±{normal_height.std():.2f}",
                        f"{normal_weight.mean():.2f}±{normal_weight.std():.2f}"],
        't统计量': [f"{height_tstat:.4f}", f"{weight_tstat:.4f}"],
        'p值': [f"{height_pvalue:.4f}", f"{weight_pvalue:.4f}"],
        '效应量(Cohen\'s d)': [f"{cohens_d_height:.4f}", f"{cohens_d_weight:.4f}"],
        '显著性': ['显著' if height_pvalue < 0.05 else '不显著',
                '显著' if weight_pvalue < 0.05 else '不显著']
    })

    logger.info(comprehensive_stats.to_string(index=False))

    # =========================== effect size interpretation ===========================
    logger.info("\n【效应量解释】")
    def interpret_cohens_d(d):
        abs_d = abs(d)
        if abs_d < 0.2:
            return "微小效应"
        elif abs_d < 0.5:
            return "小效应"
        elif abs_d < 0.8:
            return "中等效应"
        else:
            return "大效应"

    logger.info(f"身高效应量解释: {interpret_cohens_d(cohens_d_height)} (|d|={abs(cohens_d_height):.3f})")
    logger.info(f"体重效应量解释: {interpret_cohens_d(cohens_d_weight)} (|d|={abs(cohens_d_weight):.3f})")

    logger.info("\n" + "="*70)
    logger.info("【总结】")
    if height_pvalue < 0.05:
        height_direction = "更高" if preterm_height.mean() > normal_height.mean() else "更低"
        logger.info(f"- 早产组孕妇身高显著{height_direction}于正常分娩组 (p={height_pvalue:.4f})")
    else:
        logger.info(f"- 早产组与正常分娩组孕妇身高无显著差异 (p={height_pvalue:.4f})")

    if weight_pvalue < 0.05:
        weight_direction = "更重" if preterm_weight.mean() > normal_weight.mean() else "更轻"
        logger.info(f"- 早产组孕妇孕前体重显著{weight_direction}于正常分娩组 (p={weight_pvalue:.4f})")
    else:
        logger.info(f"- 早产组与正常分娩组孕妇孕前体重无显著差异 (p={weight_pvalue:.4f})")

    logger.info(f"- 所有效应量均为{interpret_cohens_d(max(abs(cohens_d_height), abs(cohens_d_weight)))}，提示临床意义{'较大' if max(abs(cohens_d_height), abs(cohens_d_weight)) >= 0.5 else '有限'}")

if dataset_to_process == "twin":
    # twin height and weight statistics
    ## calculate the mean, standard deviation and P value of height and weight of preterm birth patients in twin
    ## calculate the mean, standard deviation and P value of height and weight of term birth patients in twin


    # merge the data to get height and weight information
    df_twin_height_weight = pd.merge(df_all_dynamic_twin[['PID',]].drop_duplicates(), 
                                    twin_Demographic_table[['PID', '孕妇身高', '孕妇孕前体重', 'sptb_1_1']], 
                                    on='PID', how='left')

    # drop the rows with missing values in height and weight columns
    df_twin_height_weight_clean = df_twin_height_weight.dropna(subset=['孕妇身高', '孕妇孕前体重'])

    # define the preterm and term birth groups
    twin_preterm_group = df_twin_height_weight_clean[df_twin_height_weight_clean['sptb_1_1'].str.contains('早产', na=False)]
    twin_normal_group = df_twin_height_weight_clean[~df_twin_height_weight_clean['sptb_1_1'].str.contains('早产', na=False)]

    logger.info("=== 双胎身高体重统计分析 ===")
    logger.info(f"数据清洗后总样本数: {len(df_twin_height_weight_clean)}")
    logger.info(f"早产组样本数: {len(twin_preterm_group)} ({len(twin_preterm_group)/len(df_twin_height_weight_clean)*100:.2f}%)")
    logger.info(f"正常分娩组样本数: {len(twin_normal_group)} ({len(twin_normal_group)/len(df_twin_height_weight_clean)*100:.2f}%)")
    logger.info("\n" + "="*70)

    # =========================== overall stats ===========================
    logger.info("\n【总体统计信息】")
    logger.info("\n双胎孕妇身高总体分布:")
    twin_height_overall = df_twin_height_weight_clean['孕妇身高'].dropna()
    logger.info(f"  总样本数: {len(twin_height_overall)}")
    if len(twin_height_overall) > 0:
        logger.info(f"  平均值: {twin_height_overall.mean():.2f} cm")
        logger.info(f"  标准差: {twin_height_overall.std():.2f} cm")
        logger.info(f"  中位数: {twin_height_overall.median():.2f} cm")
        logger.info(f"  最小值: {twin_height_overall.min():.2f} cm")
        logger.info(f"  最大值: {twin_height_overall.max():.2f} cm")
        logger.info(f"  25%分位数: {twin_height_overall.quantile(0.25):.2f} cm")
        logger.info(f"  75%分位数: {twin_height_overall.quantile(0.75):.2f} cm")
    else:
        logger.info("  无数据")

    logger.info("\n双胎孕妇孕前体重总体分布:")
    twin_weight_overall = df_twin_height_weight_clean['孕妇孕前体重'].dropna()
    logger.info(f"  总样本数: {len(twin_weight_overall)}")
    if len(twin_weight_overall) > 0:
        logger.info(f"  平均值: {twin_weight_overall.mean():.2f} kg")
        logger.info(f"  标准差: {twin_weight_overall.std():.2f} kg")
        logger.info(f"  中位数: {twin_weight_overall.median():.2f} kg")
        logger.info(f"  最小值: {twin_weight_overall.min():.2f} kg")
        logger.info(f"  最大值: {twin_weight_overall.max():.2f} kg")
        logger.info(f"  25%分位数: {twin_weight_overall.quantile(0.25):.2f} kg")
        logger.info(f"  75%分位数: {twin_weight_overall.quantile(0.75):.2f} kg")
    else:
        logger.info("  无数据")

    logger.info("\n" + "="*70)

    # =========================== subgroup detailed stats ===========================
    logger.info("\n【分组详细统计分析】")

    # height stats
    logger.info("\n1. 双胎孕妇身高统计:")
    logger.info("早产组:")
    logger.info(f"  样本数: {len(twin_preterm_group)}")
    twin_preterm_height = twin_preterm_group['孕妇身高'].dropna()
    if len(twin_preterm_height) > 0:
        logger.info(f"  平均值: {twin_preterm_height.mean():.2f} cm")
        logger.info(f"  标准差: {twin_preterm_height.std():.2f} cm")
        logger.info(f"  中位数: {twin_preterm_height.median():.2f} cm")
        logger.info(f"  最小值: {twin_preterm_height.min():.2f} cm")
        logger.info(f"  最大值: {twin_preterm_height.max():.2f} cm")
        logger.info(f"  25%分位数: {twin_preterm_height.quantile(0.25):.2f} cm")
        logger.info(f"  75%分位数: {twin_preterm_height.quantile(0.75):.2f} cm")
    else:
        logger.info("  无数据")

    logger.info("\n正常分娩组:")
    logger.info(f"  样本数: {len(twin_normal_group)}")
    twin_normal_height = twin_normal_group['孕妇身高'].dropna()
    if len(twin_normal_height) > 0:
        logger.info(f"  平均值: {twin_normal_height.mean():.2f} cm")
        logger.info(f"  标准差: {twin_normal_height.std():.2f} cm")
        logger.info(f"  中位数: {twin_normal_height.median():.2f} cm")
        logger.info(f"  最小值: {twin_normal_height.min():.2f} cm")
        logger.info(f"  最大值: {twin_normal_height.max():.2f} cm")
        logger.info(f"  25%分位数: {twin_normal_height.quantile(0.25):.2f} cm")
        logger.info(f"  75%分位数: {twin_normal_height.quantile(0.75):.2f} cm")
    else:
        logger.info("  无数据")

    # height t-test
    twin_height_pvalue = np.nan
    twin_height_tstat = np.nan
    twin_cohens_d_height = np.nan

    if len(twin_preterm_height) > 1 and len(twin_normal_height) > 1:
        twin_height_tstat, twin_height_pvalue = stats.ttest_ind(twin_preterm_height, twin_normal_height)
        logger.info(f"\n身高组间比较 t-test: t={twin_height_tstat:.4f}, p={twin_height_pvalue:.4f}")
        logger.info(f"身高差异{'显著' if twin_height_pvalue < 0.05 else '不显著'} (p{'<0.05' if twin_height_pvalue < 0.05 else '≥0.05'})")

        # calculate effect size (Cohen's d)
        twin_pooled_std = np.sqrt(((len(twin_preterm_height)-1)*twin_preterm_height.std()**2 + (len(twin_normal_height)-1)*twin_normal_height.std()**2) / (len(twin_preterm_height) + len(twin_normal_height) - 2))
        twin_cohens_d_height = (twin_preterm_height.mean() - twin_normal_height.mean()) / twin_pooled_std
        logger.info(f"效应量 (Cohen's d): {twin_cohens_d_height:.4f}")
    else:
        logger.info("\n身高组间比较: 样本数不足，无法进行统计检验")

    logger.info("\n" + "-"*50)

    # weight stats
    logger.info("\n2. 双胎孕妇孕前体重统计:")
    logger.info("早产组:")
    logger.info(f"  样本数: {len(twin_preterm_group)}")
    twin_preterm_weight = twin_preterm_group['孕妇孕前体重'].dropna()
    if len(twin_preterm_weight) > 0:
        logger.info(f"  平均值: {twin_preterm_weight.mean():.2f} kg")
        logger.info(f"  标准差: {twin_preterm_weight.std():.2f} kg")
        logger.info(f"  中位数: {twin_preterm_weight.median():.2f} kg")
        logger.info(f"  最小值: {twin_preterm_weight.min():.2f} kg")
        logger.info(f"  最大值: {twin_preterm_weight.max():.2f} kg")
        logger.info(f"  25%分位数: {twin_preterm_weight.quantile(0.25):.2f} kg")
        logger.info(f"  75%分位数: {twin_preterm_weight.quantile(0.75):.2f} kg")
    else:
        logger.info("  无数据")

    logger.info("\n正常分娩组:")
    logger.info(f"  样本数: {len(twin_normal_group)}")
    twin_normal_weight = twin_normal_group['孕妇孕前体重'].dropna()
    if len(twin_normal_weight) > 0:
        logger.info(f"  平均值: {twin_normal_weight.mean():.2f} kg")
        logger.info(f"  标准差: {twin_normal_weight.std():.2f} kg")
        logger.info(f"  中位数: {twin_normal_weight.median():.2f} kg")
        logger.info(f"  最小值: {twin_normal_weight.min():.2f} kg")
        logger.info(f"  最大值: {twin_normal_weight.max():.2f} kg")
        logger.info(f"  25%分位数: {twin_normal_weight.quantile(0.25):.2f} kg")
        logger.info(f"  75%分位数: {twin_normal_weight.quantile(0.75):.2f} kg")
    else:
        logger.info("  无数据")

    # weight t-test
    twin_weight_pvalue = np.nan
    twin_weight_tstat = np.nan
    twin_cohens_d_weight = np.nan

    if len(twin_preterm_weight) > 1 and len(twin_normal_weight) > 1:
        twin_weight_tstat, twin_weight_pvalue = stats.ttest_ind(twin_preterm_weight, twin_normal_weight)
        logger.info(f"\n体重组间比较 t-test: t={twin_weight_tstat:.4f}, p={twin_weight_pvalue:.4f}")
        logger.info(f"体重差异{'显著' if twin_weight_pvalue < 0.05 else '不显著'} (p{'<0.05' if twin_weight_pvalue < 0.05 else '≥0.05'})")

        # calculate effect size (Cohen's d)
        twin_pooled_std_weight = np.sqrt(((len(twin_preterm_weight)-1)*twin_preterm_weight.std()**2 + (len(twin_normal_weight)-1)*twin_normal_weight.std()**2) / (len(twin_preterm_weight) + len(twin_normal_weight) - 2))
        twin_cohens_d_weight = (twin_preterm_weight.mean() - twin_normal_weight.mean()) / twin_pooled_std_weight
        logger.info(f"效应量 (Cohen's d): {twin_cohens_d_weight:.4f}")
    else:
        logger.info("\n体重组间比较: 样本数不足，无法进行统计检验")

    logger.info("\n" + "="*70)

    # =========================== data visualization ===========================
    if len(twin_preterm_height) > 0 and len(twin_normal_height) > 0 and len(twin_preterm_weight) > 0 and len(twin_normal_weight) > 0:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

        # height box plot
        ax1.boxplot([twin_preterm_height, twin_normal_height],
                tick_labels=['Preterm birth', 'Term delivery'])
        ax1.set_title(f'Twin maternal height by delivery group\n(p={twin_height_pvalue:.4f}, Cohen\'s d={twin_cohens_d_height:.3f})')
        ax1.set_ylabel('Height (cm)')
        ax1.grid(True, alpha=0.3)

        # weight box plot
        ax2.boxplot([twin_preterm_weight, twin_normal_weight],
                tick_labels=['Preterm birth', 'Term delivery'])
        ax2.set_title(f'Twin pre-pregnancy weight by delivery group\n(p={twin_weight_pvalue:.4f}, Cohen\'s d={twin_cohens_d_weight:.3f})')
        ax2.set_ylabel('Pre-pregnancy weight (kg)')
        ax2.grid(True, alpha=0.3)

        # height histogram
        ax3.hist([twin_preterm_height, twin_normal_height], bins=15, alpha=0.7,
                label=['Preterm birth', 'Term delivery'], color=['red', 'blue'])
        ax3.set_xlabel('Height (cm)')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Twin maternal height distribution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # weight histogram
        ax4.hist([twin_preterm_weight, twin_normal_weight], bins=15, alpha=0.7,
                label=['Preterm birth', 'Term delivery'], color=['red', 'blue'])
        ax4.set_xlabel('Pre-pregnancy weight (kg)')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Twin pre-pregnancy weight distribution')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        fig.tight_layout()
        save_preprocess_figure(
            fig,
            log_path_twin,
            "height_weight_stats",
            "twin_height_weight_stats.pdf",
            logger,
        )
        plt.close(fig)
    else:
        logger.info("样本数不足，跳过可视化")

    # =========================== comprehensive stats table ===========================
    logger.info("\n【双胎综合统计表格】")

    if len(df_twin_height_weight_clean) > 0:
        # create a detailed stats table
        twin_comprehensive_stats = pd.DataFrame({
            '指标': ['孕妇身高(cm)', '孕妇孕前体重(kg)'],
            '总体_样本数': [len(twin_height_overall), len(twin_weight_overall)],
            '总体_均值±标准差': [
                f"{twin_height_overall.mean():.2f}±{twin_height_overall.std():.2f}" if len(twin_height_overall) > 0 else "N/A",
                f"{twin_weight_overall.mean():.2f}±{twin_weight_overall.std():.2f}" if len(twin_weight_overall) > 0 else "N/A"
            ],
            '总体_中位数(Q1-Q3)': [
                f"{twin_height_overall.median():.2f}({twin_height_overall.quantile(0.25):.2f}-{twin_height_overall.quantile(0.75):.2f})" if len(twin_height_overall) > 0 else "N/A",
                f"{twin_weight_overall.median():.2f}({twin_weight_overall.quantile(0.25):.2f}-{twin_weight_overall.quantile(0.75):.2f})" if len(twin_weight_overall) > 0 else "N/A"
            ],
            '总体_范围(最小-最大)': [
                f"{twin_height_overall.min():.2f}-{twin_height_overall.max():.2f}" if len(twin_height_overall) > 0 else "N/A",
                f"{twin_weight_overall.min():.2f}-{twin_weight_overall.max():.2f}" if len(twin_weight_overall) > 0 else "N/A"
            ],
            '早产组_样本数': [len(twin_preterm_height), len(twin_preterm_weight)],
            '早产组_均值±标准差': [
                f"{twin_preterm_height.mean():.2f}±{twin_preterm_height.std():.2f}" if len(twin_preterm_height) > 0 else "N/A",
                f"{twin_preterm_weight.mean():.2f}±{twin_preterm_weight.std():.2f}" if len(twin_preterm_weight) > 0 else "N/A"
            ],
            '正常组_样本数': [len(twin_normal_height), len(twin_normal_weight)],
            '正常组_均值±标准差': [
                f"{twin_normal_height.mean():.2f}±{twin_normal_height.std():.2f}" if len(twin_normal_height) > 0 else "N/A",
                f"{twin_normal_weight.mean():.2f}±{twin_normal_weight.std():.2f}" if len(twin_normal_weight) > 0 else "N/A"
            ],
            't统计量': [
                f"{twin_height_tstat:.4f}" if not np.isnan(twin_height_tstat) else "N/A",
                f"{twin_weight_tstat:.4f}" if not np.isnan(twin_weight_tstat) else "N/A"
            ],
            'p值': [
                f"{twin_height_pvalue:.4f}" if not np.isnan(twin_height_pvalue) else "N/A", 
                f"{twin_weight_pvalue:.4f}" if not np.isnan(twin_weight_pvalue) else "N/A"
            ],
            '效应量(Cohen\'s d)': [
                f"{twin_cohens_d_height:.4f}" if not np.isnan(twin_cohens_d_height) else "N/A",
                f"{twin_cohens_d_weight:.4f}" if not np.isnan(twin_cohens_d_weight) else "N/A"
            ],
            '显著性': [
                '显著' if not np.isnan(twin_height_pvalue) and twin_height_pvalue < 0.05 else '不显著',
                '显著' if not np.isnan(twin_weight_pvalue) and twin_weight_pvalue < 0.05 else '不显著'
            ]
        })

        logger.info(twin_comprehensive_stats.to_string(index=False))
    else:
        logger.info("数据不足，无法生成综合统计表格")

    # =========================== effect size interpretation ===========================
    def interpret_cohens_d(d):
        if np.isnan(d):
            return "无法计算"
        abs_d = abs(d)
        if abs_d < 0.2:
            return "微小效应"
        elif abs_d < 0.5:
            return "小效应"
        elif abs_d < 0.8:
            return "中等效应"
        else:
            return "大效应"

    logger.info("\n【效应量解释】")
    logger.info(f"身高效应量解释: {interpret_cohens_d(twin_cohens_d_height)} (|d|={abs(twin_cohens_d_height):.3f})" if not np.isnan(twin_cohens_d_height) else "身高效应量解释: 无法计算")
    logger.info(f"体重效应量解释: {interpret_cohens_d(twin_cohens_d_weight)} (|d|={abs(twin_cohens_d_weight):.3f})" if not np.isnan(twin_cohens_d_weight) else "体重效应量解释: 无法计算")

    logger.info("\n" + "="*70)

    # =========================== data overview and summary ===========================
    logger.info(f"\n【数据概览】")
    logger.info(f"双胎总病例数: {len(df_twin_height_weight_clean)}")
    logger.info(f"双胎早产病例数: {len(twin_preterm_group)}")
    logger.info(f"双胎正常分娩病例数: {len(twin_normal_group)}")
    if len(df_twin_height_weight_clean) > 0:
        logger.info(f"双胎早产率: {len(twin_preterm_group)/len(df_twin_height_weight_clean)*100:.2f}%")
    else:
        logger.info("双胎早产率: N/A")

    logger.info("\n【总结】")
    if not np.isnan(twin_height_pvalue):
        if twin_height_pvalue < 0.05:
            twin_height_direction = "更高" if twin_preterm_height.mean() > twin_normal_height.mean() else "更低"
            logger.info(f"- 双胎早产组孕妇身高显著{twin_height_direction}于正常分娩组 (p={twin_height_pvalue:.4f})")
        else:
            logger.info(f"- 双胎早产组与正常分娩组孕妇身高无显著差异 (p={twin_height_pvalue:.4f})")
    else:
        logger.info("- 双胎身高比较: 数据不足，无法进行统计分析")

    if not np.isnan(twin_weight_pvalue):
        if twin_weight_pvalue < 0.05:
            twin_weight_direction = "更重" if twin_preterm_weight.mean() > twin_normal_weight.mean() else "更轻"
            logger.info(f"- 双胎早产组孕妇孕前体重显著{twin_weight_direction}于正常分娩组 (p={twin_weight_pvalue:.4f})")
        else:
            logger.info(f"- 双胎早产组与正常分娩组孕妇孕前体重无显著差异 (p={twin_weight_pvalue:.4f})")
    else:
        logger.info("- 双胎体重比较: 数据不足，无法进行统计分析")

    if not np.isnan(twin_cohens_d_height) and not np.isnan(twin_cohens_d_weight):
        max_effect = max(abs(twin_cohens_d_height), abs(twin_cohens_d_weight))
        logger.info(f"- 所有效应量均为{interpret_cohens_d(max_effect)}，提示临床意义{'较大' if max_effect >= 0.5 else '有限'}")
    elif not np.isnan(twin_cohens_d_height) or not np.isnan(twin_cohens_d_weight):
        available_effect = twin_cohens_d_height if not np.isnan(twin_cohens_d_height) else twin_cohens_d_weight
        logger.info(f"- 可计算的效应量为{interpret_cohens_d(available_effect)}，提示临床意义{'较大' if abs(available_effect) >= 0.5 else '有限'}")
    else:
        logger.info("- 效应量无法计算，可能由于样本量不足")

    logger.info("\n" + "="*70)
    logger.info("【备注】双胎妊娠相比单胎妊娠样本量较小，统计检验功效可能受限")


# baseline info
if dataset_to_process == "solo":
# solo
    # calculate the p value of the distribution of preterm birth history, cesarean section history and diabetes history in the solo dataset.
    try:
        enhanced_baseline_results = create_delivery_baseline_table(df_input = solo_Demographic_table, dataset = "solo", logger = logger, log_path = log_path_solo)
        if enhanced_baseline_results is not None:
            logger.info("\n=== 详细统计结果 ===")
            logger.info(enhanced_baseline_results.to_string(index=False))
    except Exception as e:
        logger.error(f"分析过程中出现错误: {e}")
        logger.info("请检查数据格式和所需列是否存在")
else:
# twin
    # calculate the p value of the distribution of preterm birth history, cesarean section history and diabetes history in the twin dataset.
    try:
        twin_enhanced_baseline_results = create_delivery_baseline_table(df_input = twin_Demographic_table, dataset = "twin", logger = logger, log_path = log_path_twin)
        if twin_enhanced_baseline_results is not None:
            logger.info("\n=== 双胎详细统计结果 ===")
            logger.info(twin_enhanced_baseline_results.to_string(index=False))
    except Exception as e:
        logger.error(f"多胎分析过程中出现错误: {e}")
        logger.info("请检查数据格式和所需列是否存在")


# compute Parity info
if dataset_to_process == "solo":
  # - Definition of nulliparous pregnant women: patients with a PID suffix of 1
  # - Definition of multiparous pregnant women: patients with a PID suffix greater than 1
  # - Calculate the number and proportion of preterm and term deliveries among nulliparous pregnant women, as well as the P value
  # - Calculate the number and proportion of preterm and term deliveries among multiparous pregnant women, as well as the P value
    try:
        parity_results, parity_p_value = analyze_parity_statistics(df_input = solo_Demographic_table, datasets = "solo", logger = logger, log_path = log_path_solo)
        logger.info(f"\n最终P值: {parity_p_value:.4f}")
    except Exception as e:
        logger.error(f"分析过程中出现错误: {e}")
        logger.info("请检查数据格式和所需列是否存在")
else: 
    try:
        twin_parity_results, twin_parity_p_value = analyze_parity_statistics(df_input = twin_Demographic_table, dataset = "twin", logger= logger, log_path = log_path_twin)
        logger.info(f"\n最终P值: {twin_parity_p_value:.4f}")
    except Exception as e:
        logger.error(f"分析过程中出现错误: {e}")
        logger.info("请检查数据格式和所需列是否存在")


# dynamic visit info statistics (applicable to both singleton and twin datasets)

if dataset_to_process == "solo":
    logger.info("\n=== Singleton dynamic visit record analysis ===")
    create_dynamic_visit_stats_table_fixed(
        df_all_dynamic_solo,
        solo_Demographic_table,
        logger=logger,
        dataset="solo",
        log_path=log_path_solo,
    )
else:
    logger.info("=== Twin dynamic visit record analysis ===")
    create_dynamic_visit_stats_table_fixed(
        df_all_dynamic_twin,
        twin_Demographic_table,
        logger=logger,
        dataset="twin",
        log_path=log_path_twin,
    )


# dynamic and static feature's mean value, standard deviation, median and missing rate statistics
    # singleton
if dataset_to_process == "solo":
    df_sum = pd.merge(df_all_dynamic_solo, solo_Demographic_table[['PID', '孕妇年龄','孕妇身高','孕妇孕前体重','孕前糖尿病','个人史_早产史','个人史_剖宫产史']], on='PID', how='left')
    df_static = static_label_solo.copy()
    df_static.reset_index(inplace=True)
    df_sum = pd.merge(df_sum,df_static[['PID','label:sptb']], on='PID', how='left')

    # calculate the mean, standard deviation, median and missing rate of dynamic features for preterm birth patients whose label:sptb column contains '早产'
    df_dynamic_stats = df_sum[df_sum['label:sptb'].str.contains('早产', na=False)].drop(columns=['PID', 'label:sptb'])
    # calculate the mean, standard deviation, median and missing rate of each column
    # choose the dynamic features by excluding PID, report time and LOS columns
    dynamic_features = [col for col in df_all_dynamic_solo.columns if col not in ['PID','报告时间','LOS']]
    df_dynamic_stats_mean = df_dynamic_stats[dynamic_features].mean()
    df_dynamic_stats_std = df_dynamic_stats[dynamic_features].std()
    df_dynamic_stats_median = df_dynamic_stats[dynamic_features].median()
    # calculate the overall missing rate
    df_dynamic_stats_missing = df_sum[dynamic_features].isnull().mean()
    # convert the missing rate to percentage format
    df_dynamic_stats_missing_percent = df_dynamic_stats_missing.apply(lambda x: f"{x:.2%}")
    # create the summary table
    df_dynamic_stats = pd.DataFrame({
        '平均值': df_dynamic_stats_mean,
        '标准差': df_dynamic_stats_std,
        '中位数': df_dynamic_stats_median,
        '缺失率': df_dynamic_stats_missing_percent
    }).reset_index().rename(columns={'index': '特征'})

    # Calculate the mean, standard deviation, median, and missing rate of the dynamic features for women with normal delivery, i.e., records where the sptb_1_1 column does not invlove preterm birth.
    df_dynamic_stats_normal = df_sum[~df_sum['label:sptb'].str.contains('早产', na=False)].drop(columns=['PID', 'label:sptb'])
    # calculate the mean, standard deviation, median and missing rate of each column
    df_dynamic_stats_normal_mean = df_dynamic_stats_normal[dynamic_features].mean()
    df_dynamic_stats_normal_std = df_dynamic_stats_normal[dynamic_features].std()
    df_dynamic_stats_normal_median = df_dynamic_stats_normal[dynamic_features].median()
    # create the summary table
    df_dynamic_stats_normal = pd.DataFrame({
        '平均值': df_dynamic_stats_normal_mean,
        '标准差': df_dynamic_stats_normal_std,
        '中位数': df_dynamic_stats_normal_median,
    }).reset_index().rename(columns={'index': '特征'})

    # Calculate the mean, standard deviation, median, and missing rate of the static features
    # for pregnant women with preterm birth, i.e., records where the label column `sptb`
    # involves preterm birth. The static features include maternal age, maternal height,
    # pre-pregnancy weight, personal history of diabetes, personal history, and history of preterm birth.
    df_static_stats = df_sum[df_sum['label:sptb'].str.contains('早产', na=False)][['孕妇年龄', '孕妇身高', '孕妇孕前体重', '孕前糖尿病', '个人史_早产史','个人史_剖宫产史']]
    # calculate the mean value, standard deviation, median and missing rate of each column
    df_static_stats_mean = df_static_stats.mean()
    df_static_stats_std = df_static_stats.std()
    df_static_stats_median = df_static_stats.median()
    df_static_stats_missing = df_sum[['孕妇年龄', '孕妇身高', '孕妇孕前体重', '孕前糖尿病', '个人史_早产史','个人史_剖宫产史']].isnull().mean()
    # convert the missing rate to percentage format
    df_static_stats_missing = df_static_stats_missing.apply(lambda x: f"{x:.2%}")
    # create the summary table
    df_static_stats = pd.DataFrame({
        '平均值': df_static_stats_mean,
        '标准差': df_static_stats_std,
        '中位数': df_static_stats_median,
        '缺失率': df_static_stats_missing
    }).reset_index().rename(columns={'index': '特征'})

    # Calculate the static features for women with normal delivery, i.e., records where
    # the label column `sptb` does not indicate preterm birth. The static features include
    # maternal age, maternal height, pre-pregnancy weight, personal history of diabetes,
    # personal history, and history of preterm birth.
    df_static_stats_normal = df_sum[~df_sum['label:sptb'].str.contains('早产', na=False)][['孕妇年龄', '孕妇身高', '孕妇孕前体重', '孕前糖尿病', '个人史_早产史','个人史_剖宫产史']]
    # calculate the mean value, standard deviation, median and missing rate of each column
    df_static_stats_normal_mean = df_static_stats_normal.mean()
    df_static_stats_normal_std = df_static_stats_normal.std()
    df_static_stats_normal_median = df_static_stats_normal.median()
    # create the summary table
    df_static_stats_normal = pd.DataFrame({
        '平均值': df_static_stats_normal_mean,
        '标准差': df_static_stats_normal_std,
        '中位数': df_static_stats_normal_median,
    }).reset_index().rename(columns={'index': '特征'})

    # Export files to logs.
    feature_summary_stats_dir = build_figure_save_dir(log_path_solo, "feature_summary_stats")
    df_dynamic_stats.to_csv(feature_summary_stats_dir / 'dynamic_stats_preterm.csv', index=False, encoding='utf-8-sig')
    df_dynamic_stats_normal.to_csv(feature_summary_stats_dir / 'dynamic_stats_normal_preterm.csv', index=False, encoding='utf-8-sig')
    df_static_stats.to_csv(feature_summary_stats_dir / 'static_stats_preterm.csv', index=False, encoding='utf-8-sig')
    df_static_stats_normal.to_csv(feature_summary_stats_dir / 'static_stats_normal_preterm.csv', index=False, encoding='utf-8-sig')
    logger.info(f"Singleton feature summary statistics saved to: {feature_summary_stats_dir}")


# compare the features' value and missing rate between the PTB group and TB group, compute the p-value.



# Compare singleton and twin feature distributions between preterm and term delivery groups.
if dataset_to_process == "solo":
    logger.info("Start processing singleton comparison statistics.")
    df_solo_results = analyze_and_compare_groups(
        df_dynamic_all=df_all_dynamic_solo,
        df_demographic=solo_Demographic_table,
        df_static_label=static_label_solo,
        group_name='solo',
        logger=logger,
        log_path=log_path_solo,
    )
else:
    logger.info("Start processing twin comparison statistics.")
    df_twin_results = analyze_and_compare_groups(
        df_dynamic_all=df_all_dynamic_twin,
        df_demographic=twin_Demographic_table,
        df_static_label=static_label_twin,
        group_name='twin',
        logger=logger,
        log_path=log_path_twin,
    )


# Twin

if dataset_to_process == "twin":
    df_sum = pd.merge(
        df_all_dynamic_twin,
        twin_Demographic_table[['PID', '孕妇年龄', '孕妇身高', '孕妇孕前体重', '孕前糖尿病', '个人史_早产史', '个人史_剖宫产史']],
        on='PID',
        how='left',
    )
    df_static = static_label_twin.copy()
    df_static.reset_index(inplace=True)
    df_sum = pd.merge(df_sum, df_static[['PID', 'label:sptb']], on='PID', how='left')

    # Calculate dynamic feature statistics for preterm birth patients.
    df_dynamic_stats = df_sum[df_sum['label:sptb'].str.contains('早产', na=False)].drop(columns=['PID', 'label:sptb'])
    # Calculate the mean, standard deviation, median and missing rate for each dynamic feature.
    dynamic_features = [col for col in df_all_dynamic_twin.columns if col not in ['PID', '报告时间', 'LOS']]
    df_dynamic_stats_mean = df_dynamic_stats[dynamic_features].mean()
    df_dynamic_stats_std = df_dynamic_stats[dynamic_features].std()
    df_dynamic_stats_median = df_dynamic_stats[dynamic_features].median()
    # Calculate the overall missing rate.
    df_dynamic_stats_missing = df_sum[dynamic_features].isnull().mean()
    # Convert the missing rate to percentage format.
    df_dynamic_stats_missing_percent = df_dynamic_stats_missing.apply(lambda x: f"{x:.2%}")
    # Create the dynamic feature summary table.
    df_dynamic_stats = pd.DataFrame({
        '平均值': df_dynamic_stats_mean,
        '标准差': df_dynamic_stats_std,
        '中位数': df_dynamic_stats_median,
        '缺失率': df_dynamic_stats_missing_percent
    }).reset_index().rename(columns={'index': '特征'})

    # Calculate dynamic feature statistics for term delivery patients.
    df_dynamic_stats_normal = df_sum[~df_sum['label:sptb'].str.contains('早产', na=False)].drop(columns=['PID', 'label:sptb'])
    # Calculate the mean, standard deviation and median for each dynamic feature.
    df_dynamic_stats_normal_mean = df_dynamic_stats_normal[dynamic_features].mean()
    df_dynamic_stats_normal_std = df_dynamic_stats_normal[dynamic_features].std()
    df_dynamic_stats_normal_median = df_dynamic_stats_normal[dynamic_features].median()
    # Create the dynamic feature summary table.
    df_dynamic_stats_normal = pd.DataFrame({
        '平均值': df_dynamic_stats_normal_mean,
        '标准差': df_dynamic_stats_normal_std,
        '中位数': df_dynamic_stats_normal_median,
    }).reset_index().rename(columns={'index': '特征'})

    # Calculate static feature statistics for preterm birth patients.
    df_static_stats = df_sum[df_sum['label:sptb'].str.contains('早产', na=False)][['孕妇年龄', '孕妇身高', '孕妇孕前体重', '孕前糖尿病', '个人史_早产史', '个人史_剖宫产史']]
    # Calculate the mean, standard deviation, median and missing rate for each static feature.
    df_static_stats_mean = df_static_stats.mean()
    df_static_stats_std = df_static_stats.std()
    df_static_stats_median = df_static_stats.median()
    df_static_stats_missing = df_sum[['孕妇年龄', '孕妇身高', '孕妇孕前体重', '孕前糖尿病', '个人史_早产史', '个人史_剖宫产史']].isnull().mean()
    # Convert the missing rate to percentage format.
    df_static_stats_missing = df_static_stats_missing.apply(lambda x: f"{x:.2%}")
    # Create the static feature summary table.
    df_static_stats = pd.DataFrame({
        '平均值': df_static_stats_mean,
        '标准差': df_static_stats_std,
        '中位数': df_static_stats_median,
        '缺失率': df_static_stats_missing
    }).reset_index().rename(columns={'index': '特征'})

    # Calculate static feature statistics for term delivery patients.
    df_static_stats_normal = df_sum[~df_sum['label:sptb'].str.contains('早产', na=False)][['孕妇年龄', '孕妇身高', '孕妇孕前体重', '孕前糖尿病', '个人史_早产史', '个人史_剖宫产史']]
    # Calculate the mean, standard deviation and median for each static feature.
    df_static_stats_normal_mean = df_static_stats_normal.mean()
    df_static_stats_normal_std = df_static_stats_normal.std()
    df_static_stats_normal_median = df_static_stats_normal.median()
    # Create the static feature summary table.
    df_static_stats_normal = pd.DataFrame({
        '平均值': df_static_stats_normal_mean,
        '标准差': df_static_stats_normal_std,
        '中位数': df_static_stats_normal_median,
    }).reset_index().rename(columns={'index': '特征'})

    # Export files to logs.
    feature_summary_stats_dir = build_figure_save_dir(log_path_twin, "feature_summary_stats")
    df_dynamic_stats.to_csv(feature_summary_stats_dir / 'dynamic_stats_preterm.csv', index=False, encoding='utf-8-sig')
    df_dynamic_stats_normal.to_csv(feature_summary_stats_dir / 'dynamic_stats_normal_preterm.csv', index=False, encoding='utf-8-sig')
    df_static_stats.to_csv(feature_summary_stats_dir / 'static_stats_preterm.csv', index=False, encoding='utf-8-sig')
    df_static_stats_normal.to_csv(feature_summary_stats_dir / 'static_stats_normal_preterm.csv', index=False, encoding='utf-8-sig')
    logger.info(f"Twin feature summary statistics saved to: {feature_summary_stats_dir}")


# Preeclampsia rate statistics
    # the Demographic_table contains two indicators:
    # 1. 子痫前期 (preeclampsia)
    # 2. 慢性高血压伴发子痫前期 (chronic hypertension with superimposed preeclampsia).
    # If either of these two indicators is 1, we define the patient as having preeclampsia.
    # Among patients with preeclampsia, calculate the count and percentage of preterm births,
    # the count and percentage of normal deliveries, and the p-value comparing these two groups.

if dataset_to_process == "solo":
    singleton_preeclampsia_results = analyze_preeclampsia(
        solo_Demographic_table,
        dataset="solo",
        logger=logger,
        log_path=log_path_solo,
    )
else:
    twin_preeclampsia_results = analyze_preeclampsia(
        twin_Demographic_table,
        dataset="twin",
        logger=logger,
        log_path=log_path_twin,
    )


# 6.7 Longitudinal feature variation

if dataset_to_process == "solo":
    logger.info("Start plotting singleton dynamic feature statistics.")
    create_dynamic_feature_statistics_plot(
        df_dynamic=df_all_dynamic_solo,
        df_demographic=solo_Demographic_table,
        dataset="solo",
        logger=logger,
        log_path=log_path_solo,
        show=False,
    )
else:
    logger.info("Start plotting twin dynamic feature statistics.")
    create_dynamic_feature_statistics_plot(
        df_dynamic=df_all_dynamic_twin,
        df_demographic=twin_Demographic_table,
        dataset="twin",
        logger=logger,
        log_path=log_path_twin,
        show=False,
    )

# Export dynamic and static checkpoint CSV files.
if dataset_to_process == "solo":
    dynamic_checkpoint_path = checkpoint_path_solo / "solo_dynamic_data_checkpoint.csv"
    static_checkpoint_path = checkpoint_path_solo / "solo_static_data_checkpoint.csv"
    static_label_checkpoint_path = checkpoint_path_solo / "solo_static_label_checkpoint.csv"
    df_all_dynamic_solo.to_csv(dynamic_checkpoint_path, index=False, encoding="utf-8-sig")
    solo_Demographic_table.to_csv(static_checkpoint_path, index=False, encoding="utf-8-sig")
    static_label_solo.to_csv(static_label_checkpoint_path, index=True, encoding="utf-8-sig")
    logger.info(f"Solo dynamic data checkpoint saved to: {dynamic_checkpoint_path}")
    logger.info(f"Solo static data checkpoint saved to: {static_checkpoint_path}")
    logger.info(f"Solo static label checkpoint saved to: {static_label_checkpoint_path}")
else:
    dynamic_checkpoint_path = checkpoint_path_twin / "twin_dynamic_data_checkpoint.csv"
    static_checkpoint_path = checkpoint_path_twin / "twin_static_data_checkpoint.csv"
    static_label_checkpoint_path = checkpoint_path_twin / "twin_static_label_checkpoint.csv"
    df_all_dynamic_twin.to_csv(dynamic_checkpoint_path, index=False, encoding="utf-8-sig")
    twin_Demographic_table.to_csv(static_checkpoint_path, index=False, encoding="utf-8-sig")
    static_label_twin.to_csv(static_label_checkpoint_path, index=True, encoding="utf-8-sig")
    logger.info(f"Twin dynamic data checkpoint saved to: {dynamic_checkpoint_path}")
    logger.info(f"Twin static data checkpoint saved to: {static_checkpoint_path}")
    logger.info(f"Twin static label checkpoint saved to: {static_label_checkpoint_path}")

# Generate the dynamic-static data file for the frontend.
front_end_dynamic_feature_list = [
    'PT', 'APTT', 'TT', 'Fib', 'Ddimer', 'PAPTT', 'PTT', 'ALT', 'AST', 'ALP',
    'TP', 'ALB', 'GLB', 'TB', 'DB', 'TBA', 'Urea', 'Cr', 'UA', 'CO2', 'Na', 'K', 'Cl',
    'Ca', 'P', 'FPG', 'TSH', 'T4', 'FT4', 'FT3', 'WBC', 'NE', 'MO', 'BAS', 'EOS', 'NE_pctn',
    'MO_pctn', 'BAS_pctn', 'EOS_pctn', 'RBC', 'Hb', 'MCV', 'RDW_CV', 'RDW_SD', 'PLT',
    'MPV', 'PCT', 'PDW', 'CL', 'MRA',
]

if dataset_to_process == "solo":
    df_front_end = df_all_dynamic_solo[['PID', '报告时间'] + front_end_dynamic_feature_list].copy()
    df_front_end = pd.merge(df_front_end, solo_Demographic_table[['PID', 'sptb_1_1']], on='PID', how='left')
    df_front_end['早产1正常分娩0'] = df_front_end['sptb_1_1'].astype(str).str.contains('早产', na=False).astype(int)
    df_front_end = pd.merge(df_front_end, solo_Demographic_table[['PID', '末次月经日期']], on='PID', how='left')
    df_front_end['实时孕周'] = (
        pd.to_datetime(df_front_end['报告时间']) - pd.to_datetime(df_front_end['末次月经日期'])
    ).dt.days // 7
    df_front_end = pd.merge(df_front_end, solo_Demographic_table, on='PID', how='left')
    front_end_output_path = front_end_path_solo / 'solo_dynamic_static_data.csv'
else:
    df_front_end = df_all_dynamic_twin[['PID', '报告时间'] + front_end_dynamic_feature_list].copy()
    df_front_end = pd.merge(df_front_end, twin_Demographic_table[['PID', 'sptb_1_1']], on='PID', how='left')
    df_front_end['早产1正常分娩0'] = df_front_end['sptb_1_1'].astype(str).str.contains('早产', na=False).astype(int)
    df_front_end = pd.merge(df_front_end, twin_Demographic_table[['PID', '末次月经日期']], on='PID', how='left')
    df_front_end['实时孕周'] = (
        pd.to_datetime(df_front_end['报告时间']) - pd.to_datetime(df_front_end['末次月经日期'])
    ).dt.days // 7
    df_front_end = pd.merge(df_front_end, twin_Demographic_table, on='PID', how='left')
    front_end_output_path = front_end_path_twin / 'twin_dynamic_static_data.csv'

df_front_end.to_csv(front_end_output_path, index=False, encoding='utf-8-sig')
logger.info(f"Frontend dynamic-static data saved to: {front_end_output_path}")


# 7. Generate time-interval features.
if dataset_to_process == "solo":
    feature_list_solo = ['PT', 'APTT', 'TT', 'Fib', 'Ddimer', 'PAPTT', 'PTT', 'ALT', 'AST', 'ALP', 'TP', 'ALB', 'GLB', 'TB', 'DB', 'TBA', 'Urea', 'Cr', 'UA', 
                        'CO2', 'Na', 'K', 'Cl', 'Ca', 'P', 'FPG', 'TSH', 'T4', 'FT4', 'FT3', 'WBC', 'NE', 'MO', 'BAS', 'EOS', 'NE_pctn', 'MO_pctn', 'BAS_pctn',
                        'EOS_pctn', 'RBC', 'Hb', 'MCV', 'RDW_CV', 'RDW_SD', 'PLT', 'MPV', 'PCT', 'PDW', 'CL', 'MRA']
    df_time_interval_solo = create_time_interval_dataframe(df_all_dynamic_solo, feature_list_solo)
    logger.info(f"Solo time-interval data rows: {len(df_time_interval_solo)}")
    logger.info(f"Solo time-interval feature count: {len(df_time_interval_solo.columns)}")
    logger.info("Solo time-interval features generated.")
else:
    feature_list_twin = [col for col in df_all_dynamic_twin.columns if col not in ['PID', '报告时间', 'LOS']]
    df_time_interval_twin = create_time_interval_dataframe(df_all_dynamic_twin, feature_list_twin)
    logger.info(f"Twin time-interval data rows: {len(df_time_interval_twin)}")
    logger.info(f"Twin time-interval feature count: {len(df_time_interval_twin.columns)}")
    logger.info("Twin time-interval features generated.")

# construct dataset
# normalization, imputation and other operations must be performed only on the training set to avoid data leakage.
if dataset_to_process == "solo":
    # Categorical feature encoding.
    # Static data.
    static_feature_list_solo = ['PID','孕妇身高', '孕妇孕前体重',
                                 '个人史_高血压史', '个人史_糖尿病史', '个人史_多囊卵巢综合征史', '个人史_妊娠期糖尿病史', '个人史_巨大儿史',
                                  '个人史_早产史', '个人史_胎膜早破史', '个人史_子宫肌瘤史', '个人史_剖宫产史', '家族史_高血压史', '家族史_糖尿病史',
                                   '妊娠期糖尿病', '孕前糖尿病', '妊娠期高血压', '妊娠合并高血压',
                                    '妊娠合并子宫肌瘤', '妊娠合并子宫腺肌病', '多囊卵巢综合征', '肾病综合征', '急性肾损伤',
                                      '肾盂肾炎', '系统性红斑狼疮', '孕妇年龄']
    logger_solo = logger

    # Remove duplicate patients.
    solo_Demographic_table.drop_duplicates(subset=['PID'], inplace=True)
    x_static_solo = solo_Demographic_table[static_feature_list_solo].copy()

    mask={}
    for col in cols['cat']:
        if col in x_static_solo.columns and solo_Demographic_table[col].dtype == 'object':
            codes,uniques=pd.factorize(x_static_solo[col])
            x_static_solo[col] = pd.Series(codes, index=solo_Demographic_table.index).replace(-1, np.nan)
            mask[col] = uniques

    logger_solo.info(static_feature_list_solo)

    ## time interval converted to multi-dimensional list

    cur_point = 0
    solo_time_interval_list = [] # List with shape (patient_num, seq_len, dynamic_dim).
    df_all_dynamic_solo.reset_index(drop=True,inplace=True)
    for PID, df_tmp in df_all_dynamic_solo.groupby('PID'):
        df_time_interval_solo_tmp = df_time_interval_solo.iloc[cur_point: cur_point + len(df_tmp)] # Get all time-series interval data for the current PID.
        cur_point += len(df_tmp)
        solo_time_interval_list.append(df_time_interval_solo_tmp.values.tolist())
    logger_solo.info('单胎时间间隔数据转换为列表完成！')
else:
    # Categorical feature encoding.
    # Static data.
    # twin cohort has 28 static features (excluding (sIUGR, 选择性胎儿生长受限)).
    static_feature_list_twin = ['PID','孕妇身高', '孕妇孕前体重',
                                      '个人史_高血压史', '个人史_糖尿病史', '个人史_妊娠期糖尿病史', '个人史_早产史', '个人史_胎膜早破史',
                                     '个人史_子宫肌瘤史', '个人史_剖宫产史', '家族史_高血压史', '家族史_糖尿病史', '妊娠期糖尿病',
                                     '孕前糖尿病', '妊娠期高血压', '妊娠合并高血压', '妊娠合并子宫肌瘤', '妊娠合并子宫腺肌病',
                                       '绒毛膜性', '多囊卵巢综合征', '肾病综合征', '急性肾损伤', '肾盂肾炎', '阻塞性睡眠呼吸暂停', '阻塞性睡眠呼吸障碍',
                                       '复发性流产史', '系统性红斑狼疮', '抗磷脂抗体综合征','孕妇年龄']
    logger_twin = logger
    twin_Demographic_table = twin_Demographic_table
    df_all_dynamic_twin = df_all_dynamic_twin
    df_time_interval_twin = df_time_interval_twin
    static_label_twin = static_label_twin
    processed_data_path_twin = processed_data_path_twin
    dataset_to_use = "twin"

    # Remove duplicate patients.
    twin_Demographic_table.drop_duplicates(subset=['PID'], inplace=True)
    x_static_twin = twin_Demographic_table[static_feature_list_twin].copy()

    mask={}
    for col in cols['cat']:
        if col in x_static_twin.columns and twin_Demographic_table[col].dtype == 'object':
            codes,uniques=pd.factorize(x_static_twin[col])
            x_static_twin[col] = pd.Series(codes, index=twin_Demographic_table.index).replace(-1, np.nan)
            mask[col] = uniques

    logger_twin.info(static_feature_list_twin)

    ## 7.2 time interval converted to multi-dimensional list

    cur_point = 0
    twin_time_interval_list = []
    df_all_dynamic_twin.reset_index(drop=True,inplace=True)
    for PID, df_tmp in df_all_dynamic_twin.groupby('PID'):
        df_time_interval_twin_tmp = df_time_interval_twin.iloc[cur_point: cur_point + len(df_tmp)] # Get all time-series interval data for the current PID.
        cur_point += len(df_tmp)
        twin_time_interval_list.append(df_time_interval_twin_tmp.values.tolist())
    logger_twin.info('双胎时间间隔数据转换为列表完成！')


# Generate 10-fold datasets.
    # Perform normalization, missing-value imputation, and related preprocessing within each fold to avoid data leakage
if dataset_to_process == "solo":

    # Ensure the PID order is consistent across all tables.
    logger_solo.info(f'单胎动态特征的病人数量: {len(df_all_dynamic_solo["PID"].unique())},前几个病人的pid是: {df_all_dynamic_solo["PID"].unique()[:20]}')
    logger_solo.info(f'单胎静态特征的病人数量: {len(x_static_solo["PID"].unique())},前几个病人的pid是: {x_static_solo["PID"].unique()[:20]}')
    logger_solo.info(f'单胎标签的病人数量: {len(static_label_solo)},前几个病人的pid是: {static_label_solo.index[:20]}')


    # Process singleton data.
    # Encode categorical labels.
    analysis_label_solo= static_label_solo['label:sptb'].copy()
    analysis_label_mask_solo, unique_labels_solo = pd.factorize(analysis_label_solo)
    logger_solo.info(f'案例分析用的label编码的顺序为:{unique_labels_solo}')
    static_label_solo['label:sptb'] = static_label_solo['label:sptb'].str.contains('早产', na=False).astype(int)
    solo_dynamic_feature_list = feature_list_solo
    solo_static_feature_list = [col for col in static_feature_list_solo if col not in ['PID'] ]
    # Generate the dataset first.
    basetime = pd.to_datetime(pd.Series('1900-01-01'))[0]# Baseline time.
    solo_PDID2idx = {}
    solo_y_cls_list = []
    solo_y_reg_list=[]
    solo_y_pregnant_week=[]
    solo_missing_mask_list = []
    solo_timestap_list = []
    missing_mask_list_solo = []
    PID_list=[]
    solo_y_nan_mask_list = []
    solo_time_interval=[]
    analysis_label_mask_list_solo = []
    for idx, (PID, df_tmp) in enumerate(df_all_dynamic_solo.groupby('PID')):
        df_tmp.sort_values(by='报告时间',inplace=True)
        tmp_timestap = []# Days from the baseline time for each test.
        tmp_y_cls = []# Label for each test.
        tmp_y_reg=[]
        tmp_nan_mask = []
        tmp_time_interval= []# Time interval for each test.
        temp_pregnant_week = []# Gestational week for each test.
        for i in range(len(df_tmp)):
            delta_t=(pd.to_datetime(static_label_solo.loc[PID]['分娩日期']) - df_tmp.iloc[i]['报告时间']).days/7 # Calculate weeks from delivery.
            ga=(pd.to_datetime(df_tmp.iloc[i]['报告时间']) - static_label_solo.loc[PID]['末次月经日期']).days/7
            # Calculate days from baseline time to the current test time.
            cur_timestap = (df_tmp.iloc[i]['报告时间'] - basetime).days#基准时间到目前检测时间的天数
            if static_label_solo.loc[PID,'label:sptb'] == 1:
                if delta_t>=0 and ga >=14:# Report time is before delivery and after 14 gestational weeks.
                    tmp_y_cls.append(1)
                    tmp_y_reg.append(delta_t)
                    tmp_nan_mask.append(0)
                else: # Report time is before delivery but before 14 gestational weeks.
                    tmp_y_cls.append(np.nan)
                    tmp_y_reg.append(np.nan)
                    tmp_nan_mask.append(1)
            else:
                if delta_t>=0 and ga >=14:# Term delivery and after 14 gestational weeks.
                    tmp_y_cls.append(0)
                    tmp_y_reg.append(delta_t)
                    tmp_nan_mask.append(0)
                else:# Term delivery but before 14 gestational weeks.
                    tmp_y_cls.append(np.nan)
                    tmp_y_reg.append(np.nan)
                    tmp_nan_mask.append(1)
            tmp_time_interval.append(solo_time_interval_list[idx][i])# Add the time interval.
            tmp_timestap.append(cur_timestap)
            temp_pregnant_week.append(ga)
        analysis_label_mask_list_solo.append(analysis_label_mask_solo[idx])# Add the label encoding for analysis.
        PID_list.append(PID)
        solo_y_cls_list.append(tmp_y_cls)
        solo_y_reg_list.append(tmp_y_reg)
        solo_y_nan_mask_list.append(tmp_nan_mask)
        solo_y_pregnant_week.append(temp_pregnant_week)
        solo_timestap_list.append([item - tmp_timestap[0] for item in tmp_timestap]) # Privacy protection: calculate relative time intervals.
        tmp_missing = df_tmp[solo_dynamic_feature_list].isnull().astype('uint8')
        missing_mask_list_solo.append(tmp_missing.values.tolist())# Missing-value mask list across all time points for this patient (seq_length, featureNum).
        solo_time_interval.append(tmp_time_interval)


    grouped = df_all_dynamic_solo.groupby('PID')
    patients = np.array(list(grouped.groups.keys()))
    if export_final_training_dataset_solo:
        export_final_training_dataset(
            processed_data_path_solo / "final",
            df_all_dynamic_solo,
            x_static_solo,
            solo_dynamic_feature_list,
            solo_y_cls_list,
            solo_y_reg_list,
            PID_list,
            solo_y_nan_mask_list,
            solo_timestap_list,
            solo_y_pregnant_week,
            solo_time_interval,
            missing_mask_list_solo,
            logger_solo,
            "Solo",
            analysis_label_mask_list_solo,
        )
        fold_splits_solo = []
    else:
        num_folds = 10
        kf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
        fold_splits_solo = enumerate(kf.split(patients, static_label_solo['label:sptb']))
    for fold, (train_val_index, test_index) in fold_splits_solo:
        train_index, val_index = train_test_split(train_val_index, test_size=1/(num_folds-1), random_state=seed, \
                                        stratify=[static_label_solo.loc[:,'label:sptb'][idx] for idx in train_val_index])
        # Training set.
        train_boolean_mask_series = x_static_solo['PID'].isin(patients[train_index])
        train_y_cls=[i for i ,j in zip(solo_y_cls_list,train_boolean_mask_series) if j ]
        train_y_reg=[i for i ,j in zip(solo_y_reg_list,train_boolean_mask_series) if j ]
        train_y=[[[i,j] for i,j in zip(k, l)] for k, l in zip(train_y_cls, train_y_reg)]
        train_pid=[i for i ,j in zip(PID_list,train_boolean_mask_series) if j ]
        train_nan_mask=[[i for i in k] for k,l in zip(solo_y_nan_mask_list,train_boolean_mask_series) if l ]
        train_time_stamp_list = [[i for i in k] for k,l in zip(solo_timestap_list,train_boolean_mask_series) if l ]
        train_pregnant_week=[[i for i in k] for k,l in zip(solo_y_pregnant_week,train_boolean_mask_series) if l ]
        train_time_interval=[[i for i in k] for k,l in zip(solo_time_interval,train_boolean_mask_series) if l ]
        train_missing_mask_list = [i for i,j in zip(missing_mask_list_solo,train_boolean_mask_series) if j ]
        # Dynamic and static features.
        train_x = df_all_dynamic_solo[df_all_dynamic_solo['PID'].isin(patients[train_index])].copy()
        train_x_static = x_static_solo[x_static_solo['PID'].isin(patients[train_index])].copy()
        # Impute missing values.
        # Delete columns that are completely missing.
        solo_dynamic_median = train_x[solo_dynamic_feature_list].agg('median', skipna=True)
        solo_static_feature_list = [col for col in train_x_static.columns if col not in ['PID','sptb_1_1']]
        solo_static_median = train_x_static[solo_static_feature_list].agg('median', skipna=True)
        # Impute missing values at the patient level.
        train_x,train_x_static= forward_fill_pipeline_dynamic_static(train_x,train_x_static, solo_dynamic_median,solo_static_median,solo_static_feature_list,solo_dynamic_feature_list)

        # Calculate dynamic feature means and standard deviations only on the training set.
        dynamic_mean = train_x[solo_dynamic_feature_list].mean(skipna=True)
        dynamic_std = train_x[solo_dynamic_feature_list].std(skipna=True, ddof=1)  # Use ddof=1 to calculate the sample standard deviation.
        static_mean= train_x_static[solo_static_feature_list].mean(skipna=True)
        static_std= train_x_static[solo_static_feature_list].std(skipna=True, ddof=1)  # Use ddof=1 to calculate the sample standard deviation.

        train_x  = normalize_df_with_statistics(train_x, solo_dynamic_feature_list, dynamic_mean, dynamic_std)
        train_x_static = normalize_df_with_statistics(train_x_static, solo_static_feature_list, static_mean, static_std)

        train_x_3d_list = []
        for _, group_df in train_x.groupby('PID'):
            sequence_data = group_df[solo_dynamic_feature_list].values.tolist()
            train_x_3d_list.append(sequence_data)
        train_x_static_3d_list = [i for i in train_x_static[solo_static_feature_list].values.tolist()]
        #los_info
        los_info_list=list(itertools.chain.from_iterable(train_y_reg))
        los_info_np_array = np.array(los_info_list, dtype=float)
        los_info_solo={'los_mean':np.nanmean(los_info_np_array),'los_std':np.nanstd(los_info_np_array, ddof=1), 'los_median':np.nanmedian(los_info_np_array)}
        los_array=np.array([np.nanmax(np.array(i, dtype=float)) for i in train_y_reg],dtype=float)
        los_p95 = np.nanpercentile(los_array, 95);los_p5 = np.nanpercentile(los_array, 5)
        filtered_los = np.array(los_array[(los_array >= los_p5) & (los_array <= los_p95)])
        los_info_solo.update({"large_los": los_p95.item(), "threshold": np.nanmean(filtered_los)*0.5})
        # Save training-set feature statistics for validation/inference reuse.
        mean_dict = dynamic_mean.to_dict()
        std_dict = dynamic_std.to_dict()
        median_dict = solo_dynamic_median.to_dict()
        static_mean_dict = static_mean.to_dict()
        static_std_dict = static_std.to_dict()
        static_median_dict = solo_static_median.to_dict()
        feature_norm_info = {
            # Backward-compatible dynamic feature statistics.
            'mean': mean_dict,
            'std': std_dict,
            'median': median_dict,
            # Explicit dynamic/static statistics for external validation.
            'dynamic_mean': mean_dict,
            'dynamic_std': std_dict,
            'dynamic_median': median_dict,
            'static_mean': static_mean_dict,
            'static_std': static_std_dict,
            'static_median': static_median_dict,
            'dynamic_features': solo_dynamic_feature_list,
            'static_features': solo_static_feature_list,
        }
        logger_solo.info("Generated feature statistics dictionary (sample):")
        logger_solo.info({k: v for i, (k, v) in enumerate(feature_norm_info['mean'].items()) if i < 3})
        logger_solo.info({k: v for i, (k, v) in enumerate(feature_norm_info['static_mean'].items()) if i < 3})
        # Normalize y_reg.
        mean_to_use = los_info_solo['los_mean']
        std_to_use = los_info_solo['los_std']
        cap_value = los_info_solo.get('large_los')
        train_y_normalized = normalize_y_reg(train_y, mean_to_use, std_to_use, cap_value)

        # Validation set.
        val_boolean_mask_series = x_static_solo['PID'].isin(patients[val_index])
        val_y_cls=[i for i ,j in zip(solo_y_cls_list,val_boolean_mask_series) if j ]
        val_y_reg=[i for i ,j in zip(solo_y_reg_list,val_boolean_mask_series) if j ]
        val_y=[[[i,j] for i,j in zip(k, l)] for k, l in zip(val_y_cls, val_y_reg)]
        val_pid=[i for i ,j in zip(PID_list,val_boolean_mask_series) if j ]
        val_nan_mask=[[i for i in k] for k,l in zip(solo_y_nan_mask_list,val_boolean_mask_series) if l ]
        val_time_stamp_list = [[i for i in k] for k,l in zip(solo_timestap_list,val_boolean_mask_series) if l ]
        val_time_interval=[[i for i in k] for k,l in zip(solo_time_interval,val_boolean_mask_series) if l ]
        val_pregnant_week=[[i for i in k] for k,l in zip(solo_y_pregnant_week,val_boolean_mask_series) if l ]
        val_missing_mask_list = [i for i,j in zip(missing_mask_list_solo,val_boolean_mask_series) if j ]
        # Impute missing values and normalize.
        val_x = df_all_dynamic_solo[df_all_dynamic_solo['PID'].isin(patients[val_index])].copy()
        val_x_static = x_static_solo[x_static_solo['PID'].isin(patients[val_index])].copy()
        val_x,val_x_static= forward_fill_pipeline_dynamic_static(val_x,val_x_static, solo_dynamic_median,solo_static_median,solo_static_feature_list,solo_dynamic_feature_list)
        val_x  = normalize_df_with_statistics(val_x, solo_dynamic_feature_list, dynamic_mean, dynamic_std)
        val_x_static = normalize_df_with_statistics(val_x_static, solo_static_feature_list, static_mean, static_std)
        # Normalize y_reg.
        val_y_normalized = normalize_y_reg(val_y, mean_to_use, std_to_use, cap_value)
        val_x_3d_list = []
        for _, group_df in val_x.groupby('PID'):
            sequence_data = group_df[solo_dynamic_feature_list].values.tolist()
            val_x_3d_list.append(sequence_data)
        val_x_static_3d_list = [i for i in val_x_static[solo_static_feature_list].values.tolist()]

        # Test set.
        test_boolean_mask_series = x_static_solo['PID'].isin(patients[test_index])
        test_y_cls=[i for i ,j in zip(solo_y_cls_list,test_boolean_mask_series) if j ]
        test_y_reg=[i for i ,j in zip(solo_y_reg_list,test_boolean_mask_series) if j ]
        test_y=[[[i,j] for i,j in zip(k, l)] for k, l in zip(test_y_cls, test_y_reg)]
        test_pid=[i for i ,j in zip(PID_list,test_boolean_mask_series) if j ]
        test_nan_mask=[[i for i in k] for k,l in zip(solo_y_nan_mask_list,test_boolean_mask_series) if l ]
        test_time_stamp_list = [[i for i in k] for k,l in zip(solo_timestap_list,test_boolean_mask_series) if l ]
        test_pregnant_week=[[i for i in k] for k,l in zip(solo_y_pregnant_week,test_boolean_mask_series) if l ] 
        test_time_interval = [[i for i in k] for k,l in zip(solo_time_interval,test_boolean_mask_series) if l ]
        test_analysis_label_mask = [i for i,j in zip(analysis_label_mask_list_solo,test_boolean_mask_series) if j]
        test_missing_mask_list = [i for i,j in zip(missing_mask_list_solo,test_boolean_mask_series) if j]
        # Impute missing values and normalize.
        test_x = df_all_dynamic_solo[df_all_dynamic_solo['PID'].isin(patients[test_index])].copy()
        test_x_static = x_static_solo[x_static_solo['PID'].isin(patients[test_index])].copy()
        test_x, test_x_static = forward_fill_pipeline_dynamic_static(test_x, test_x_static, solo_dynamic_median, solo_static_median, solo_static_feature_list,solo_dynamic_feature_list)
        test_x = normalize_df_with_statistics(test_x, solo_dynamic_feature_list, dynamic_mean, dynamic_std)
        test_x_static = normalize_df_with_statistics(test_x_static, solo_static_feature_list, static_mean, static_std)

        # Normalize y_reg.
        mean_to_use = los_info_solo['los_mean']
        std_to_use = los_info_solo['los_std']
        cap_value = los_info_solo.get('large_los')
        test_y_normalized = normalize_y_reg(test_y, mean_to_use, std_to_use, cap_value)

        test_x_3d_list = []
        for _, group_df in test_x.groupby('PID'):
            sequence_data = group_df[solo_dynamic_feature_list].values.tolist()
            test_x_3d_list.append(sequence_data)
        test_x_static_3d_list = [i for i in test_x_static[solo_static_feature_list].values.tolist()]

        fold_dir_solo = os.path.join(processed_data_path_solo, f'fold_{fold}')
        Path(fold_dir_solo).mkdir(parents=True, exist_ok=True)
        # Generate datasets.
        pd.to_pickle(train_x_3d_list, os.path.join(fold_dir_solo, "train_x.pkl"))
        pd.to_pickle(train_x_static_3d_list, os.path.join(fold_dir_solo, "train_x_static.pkl"))
        pd.to_pickle(train_y_normalized, os.path.join(fold_dir_solo, "train_y.pkl"))
        pd.to_pickle(train_nan_mask, os.path.join(fold_dir_solo, "train_y_nan_mask.pkl"))
        pd.to_pickle(train_pid, os.path.join(fold_dir_solo, "train_pid.pkl"))
        pd.to_pickle(los_info_solo, os.path.join(fold_dir_solo, "los_info.pkl"))
        pd.to_pickle(feature_norm_info, os.path.join(fold_dir_solo, "feature_norm_info.pkl"))
        pd.to_pickle(train_time_stamp_list, os.path.join(fold_dir_solo, "train_time_stamp.pkl"))
        pd.to_pickle(train_pregnant_week, os.path.join(fold_dir_solo, "train_pregnant_week.pkl"))
        pd.to_pickle(train_time_interval, os.path.join(fold_dir_solo, "train_time_interval.pkl"))
        pd.to_pickle(train_missing_mask_list, os.path.join(fold_dir_solo, "train_missing_mask.pkl"))

        pd.to_pickle(val_x_3d_list, os.path.join(fold_dir_solo, "val_x.pkl"))
        pd.to_pickle(val_x_static_3d_list, os.path.join(fold_dir_solo, "val_x_static.pkl"))
        pd.to_pickle(val_y_normalized, os.path.join(fold_dir_solo, "val_y.pkl"))
        pd.to_pickle(val_nan_mask, os.path.join(fold_dir_solo, "val_y_nan_mask.pkl"))
        pd.to_pickle(val_pid, os.path.join(fold_dir_solo, "val_pid.pkl"))
        pd.to_pickle(val_time_stamp_list, os.path.join(fold_dir_solo, "val_time_stamp.pkl"))
        pd.to_pickle(val_pregnant_week, os.path.join(fold_dir_solo, "val_pregnant_week.pkl"))
        pd.to_pickle(val_time_interval, os.path.join(fold_dir_solo, "val_time_interval.pkl"))
        pd.to_pickle(val_missing_mask_list, os.path.join(fold_dir_solo, "val_missing_mask.pkl"))

        pd.to_pickle(test_x_3d_list, os.path.join(fold_dir_solo, "test_x.pkl"))
        pd.to_pickle(test_x_static_3d_list, os.path.join(fold_dir_solo, "test_x_static.pkl"))
        pd.to_pickle(test_y_normalized, os.path.join(fold_dir_solo, "test_y.pkl"))
        pd.to_pickle(test_nan_mask, os.path.join(fold_dir_solo, "test_y_nan_mask.pkl"))
        pd.to_pickle(test_pid, os.path.join(fold_dir_solo, "test_pid.pkl"))
        pd.to_pickle(test_missing_mask_list, os.path.join(fold_dir_solo, "test_missing_mask.pkl"))

        pd.to_pickle(test_analysis_label_mask, os.path.join(fold_dir_solo, "test_analysis_label_mask.pkl"))
        pd.to_pickle(test_time_stamp_list, os.path.join(fold_dir_solo, "test_time_stamp.pkl"))
        pd.to_pickle(test_pregnant_week, os.path.join(fold_dir_solo, "test_pregnant_week.pkl"))
        pd.to_pickle(test_time_interval, os.path.join(fold_dir_solo, "test_time_interval.pkl"))
        logger_solo.info(f'单胎第{fold}折数据集生成完成！')


        logger_solo.info(f'单胎静态特征为:{solo_static_feature_list}')
        logger_solo.info(f'单胎动态特征为:{solo_dynamic_feature_list}')


        max_time_series_length = max([len(i) for _,i  in train_x.groupby('PID')])
        max_time_series_length_1 = max([len(i) for _,i in val_x.groupby('PID')])
        max_time_series_length_2 = max([len(i) for _,i in test_x.groupby('PID')])

        logger_solo.info(f'训练集第{fold}折里最长时间序列长度:{max_time_series_length}')
        logger_solo.info(f'验证集第{fold}折里最长时间序列长度:{max_time_series_length_1}')
        logger_solo.info(f'测试集第{fold}折里最长时间序列长度:{max_time_series_length_2}')
        logger_solo.info(f'labdim:{len(val_x_3d_list[0][0])}')
        logger_solo.info(f'demodim:{len(val_x_static_3d_list[0])}')

if dataset_to_process == "twin":
    ### 7.3.2 Twin dataset

    x_static_twin.sort_values(by='PID', inplace=True)
    df_all_dynamic_twin.sort_values(by='PID', inplace=True)


    # Process twin data.
    # Encode categorical labels.
    static_label_twin['label:sptb'] = static_label_twin['label:sptb'].str.contains('早产', na=False).astype(int)
    twin_dynamic_feature_list = feature_list_twin
    twin_static_feature_list = [col for col in static_feature_list_twin if col not in ['PID'] ]
    # Generate the dataset first.
    basetime = pd.to_datetime(pd.Series('1900-01-01'))[0]# Baseline time.
    twin_PDID2idx = {}
    twin_y_cls_list = []
    twin_y_reg_list=[]
    twin_timestap_list = []
    twin_pregnant_week=[]
    missing_mask_list_twin = []
    PID_list=[]
    twin_y_nan_mask_list = []
    twin_time_interval=[]
    for idx, (PID, df_tmp) in enumerate(df_all_dynamic_twin.groupby('PID')):
        df_tmp.sort_values(by='报告时间',inplace=True)
        tmp_timestap = []# Days from the baseline time for each test.
        tmp_y_cls = []# Label for each test.
        tmp_y_reg=[]
        tmp_nan_mask = []
        tmp_time_interval= []# Time interval for each test.
        tmp_pregnant_week=[]
        for i in range(len(df_tmp)):
            delta_t=(pd.to_datetime(static_label_twin.loc[PID]['分娩日期']) - df_tmp.iloc[i]['报告时间']).days/7 # Calculate weeks from delivery.
            ga=(pd.to_datetime(df_tmp.iloc[i]['报告时间']) - static_label_twin.loc[PID]['末次月经日期']).days/7
            # Calculate days from baseline time to the current test time.
            cur_timestap = (df_tmp.iloc[i]['报告时间'] - basetime).days#基准时间到目前检测时间的天数
            if static_label_twin.loc[PID,'label:sptb'] == 1:
                if delta_t>=0 and ga >=14:# Report time is before delivery and after 14 gestational weeks.
                    tmp_y_cls.append(1)
                    tmp_y_reg.append(delta_t)
                    tmp_nan_mask.append(0)
                else: # Report time is before delivery but before 14 gestational weeks.
                    tmp_y_cls.append(np.nan)
                    tmp_y_reg.append(np.nan)
                    tmp_nan_mask.append(1)
            else:
                if delta_t>=0 and ga >=14:# Term delivery and after 14 gestational weeks.
                    tmp_y_cls.append(0)
                    tmp_y_reg.append(delta_t)
                    tmp_nan_mask.append(0)
                else:# Term delivery but before 14 gestational weeks.
                    tmp_y_cls.append(np.nan)
                    tmp_y_reg.append(np.nan)
                    tmp_nan_mask.append(1)
            tmp_timestap.append(cur_timestap)
            tmp_time_interval.append(twin_time_interval_list[idx][i])
            tmp_pregnant_week.append(ga)
        twin_pregnant_week.append(tmp_pregnant_week)
        PID_list.append(PID)
        twin_y_cls_list.append(tmp_y_cls)
        twin_y_reg_list.append(tmp_y_reg)
        twin_y_nan_mask_list.append(tmp_nan_mask) # Feature missing-value mask.
        twin_timestap_list.append([item - tmp_timestap[0] for item in tmp_timestap]) # Privacy protection: calculate relative time intervals.
        tmp_missing = df_tmp[twin_dynamic_feature_list].isnull().astype('uint8')
        missing_mask_list_twin.append(tmp_missing.values.tolist())# Missing-value mask list across all time points for this patient (seq_length, featureNum).
        twin_time_interval.append(tmp_time_interval)

    grouped = df_all_dynamic_twin.groupby('PID')
    patients = np.array(list(grouped.groups.keys()))
    if export_final_training_dataset_twin:
        export_final_training_dataset(
            processed_data_path_twin / "final",
            df_all_dynamic_twin,
            x_static_twin,
            twin_dynamic_feature_list,
            twin_y_cls_list,
            twin_y_reg_list,
            PID_list,
            twin_y_nan_mask_list,
            twin_timestap_list,
            twin_pregnant_week,
            twin_time_interval,
            missing_mask_list_twin,
            logger_twin,
            "Twin",
        )
        fold_splits_twin = []
    else:
        num_folds = 10
        kf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
        fold_splits_twin = enumerate(kf.split(patients, static_label_twin['label:sptb']))
    for fold, (train_val_index, test_index) in fold_splits_twin:
        train_index, val_index = train_test_split(train_val_index, test_size=1/(num_folds-1), random_state=seed, \
                                        stratify=[static_label_twin.loc[:,'label:sptb'][idx] for idx in train_val_index])
        # Training set.
        train_boolean_mask_series = x_static_twin['PID'].isin(patients[train_index])
        train_y_cls=[i for i ,j in zip(twin_y_cls_list,train_boolean_mask_series) if j ]
        train_y_reg=[i for i ,j in zip(twin_y_reg_list,train_boolean_mask_series) if j ]
        train_y=[[[i,j] for i,j in zip(k, l)] for k, l in zip(train_y_cls, train_y_reg)]
        train_pid=[i for i ,j in zip(PID_list,train_boolean_mask_series) if j ]
        train_nan_mask=[[i for i in k] for k,l in zip(twin_y_nan_mask_list,train_boolean_mask_series) if l ]
        train_time_stamp_list = [[i for i in k] for k,l in zip(twin_timestap_list,train_boolean_mask_series) if l ] # Relative timestamps.
        train_pregnant_week=[[i for i in k] for k,l in zip(twin_pregnant_week,train_boolean_mask_series) if l ]
        train_time_interval=[[i for i in k] for k,l in zip(twin_time_interval,train_boolean_mask_series) if l ]
        train_missing_mask_list = [i for i,j in zip(missing_mask_list_twin,train_boolean_mask_series) if j ]
        # Normalize.
        train_x = df_all_dynamic_twin[df_all_dynamic_twin['PID'].isin(patients[train_index])].copy()
        train_x_static = x_static_twin[x_static_twin['PID'].isin(patients[train_index])].copy()

        # Impute missing values.
        # Delete columns that are completely missing.
        twin_dynamic_median = train_x[twin_dynamic_feature_list].agg('median', skipna=True)
        twin_static_feature_list = [col for col in train_x_static.columns if col not in ['PID','sptb_1_1']]
        twin_static_median = train_x_static[twin_static_feature_list].agg('median', skipna=True)
        # Impute missing values at the patient level.
        train_x,train_x_static= forward_fill_pipeline_dynamic_static(train_x,train_x_static, twin_dynamic_median,twin_static_median,twin_static_feature_list,twin_dynamic_feature_list)

        # Calculate dynamic feature means and standard deviations only on the training set.
        dynamic_mean = train_x[twin_dynamic_feature_list].mean(skipna=True)
        dynamic_std = train_x[twin_dynamic_feature_list].std(skipna=True, ddof=1)  # Use ddof=1 to calculate the sample standard deviation.
        static_mean= train_x_static[twin_static_feature_list].mean(skipna=True)
        static_std= train_x_static[twin_static_feature_list].std(skipna=True, ddof=1)  # Use ddof=1 to calculate the sample standard deviation.

        train_x  = normalize_df_with_statistics(train_x, twin_dynamic_feature_list, dynamic_mean, dynamic_std)
        train_x_static = normalize_df_with_statistics(train_x_static, twin_static_feature_list, static_mean, static_std)


        train_x_3d_list = []
        for _, group_df in train_x.groupby('PID'):
            sequence_data = group_df[twin_dynamic_feature_list].values.tolist()
            train_x_3d_list.append(sequence_data)
        train_x_static_3d_list = [i for i in train_x_static[twin_static_feature_list].values.tolist()]
        #los_info
        los_info_list=list(itertools.chain.from_iterable(train_y_reg))
        los_info_np_array = np.array(los_info_list, dtype=float)
        los_info_twin={'los_mean':np.nanmean(los_info_np_array),'los_std':np.nanstd(los_info_np_array, ddof=1), 'los_median':np.nanmedian(los_info_np_array)}
        los_array=np.array([np.nanmax(np.array(i, dtype=float)) for i in train_y_reg],dtype=float)
        los_p95 = np.nanpercentile(los_array, 95);los_p5 = np.nanpercentile(los_array, 5)
        filtered_los = np.array(los_array[(los_array >= los_p5) & (los_array <= los_p95)])
        los_info_twin.update({"large_los": los_p95.item(), "threshold": np.nanmean(filtered_los)*0.5})
        # Save training-set feature statistics for validation/inference reuse.
        mean_dict = dynamic_mean.to_dict()
        std_dict = dynamic_std.to_dict()
        median_dict = twin_dynamic_median.to_dict()
        static_mean_dict = static_mean.to_dict()
        static_std_dict = static_std.to_dict()
        static_median_dict = twin_static_median.to_dict()
        feature_norm_info = {
            # Backward-compatible dynamic feature statistics.
            'mean': mean_dict,
            'std': std_dict,
            'median': median_dict,
            # Explicit dynamic/static statistics for external validation.
            'dynamic_mean': mean_dict,
            'dynamic_std': std_dict,
            'dynamic_median': median_dict,
            'static_mean': static_mean_dict,
            'static_std': static_std_dict,
            'static_median': static_median_dict,
            'dynamic_features': twin_dynamic_feature_list,
            'static_features': twin_static_feature_list,
        }
        logger_twin.info("Generated feature statistics dictionary (sample):")
        logger_twin.info({k: v for i, (k, v) in enumerate(feature_norm_info['mean'].items()) if i < 3})
        logger_twin.info({k: v for i, (k, v) in enumerate(feature_norm_info['static_mean'].items()) if i < 3})
        # Normalize y_reg.
        mean_to_use = los_info_twin['los_mean']
        std_to_use = los_info_twin['los_std']
        cap_value = los_info_twin.get('large_los')
        train_y_normalized = normalize_y_reg(train_y, mean_to_use, std_to_use, cap_value)   

        # Validation set.
        val_boolean_mask_series = x_static_twin['PID'].isin(patients[val_index])
        val_y_cls=[i for i ,j in zip(twin_y_cls_list,val_boolean_mask_series) if j ]
        val_y_reg=[i for i ,j in zip(twin_y_reg_list,val_boolean_mask_series) if j ]
        val_y=[[[i,j] for i,j in zip(k, l)] for k, l in zip(val_y_cls, val_y_reg)]
        val_pid=[i for i ,j in zip(PID_list,val_boolean_mask_series) if j ]
        val_nan_mask=[i for i ,j in zip(twin_y_nan_mask_list,val_boolean_mask_series) if j ]
        val_time_stamp_list = [[i for i in k] for k,l in zip(twin_timestap_list,val_boolean_mask_series) if l ]
        val_pregnant_week=[[i for i in k] for k,l in zip(twin_pregnant_week,val_boolean_mask_series) if l ]
        val_time_interval=[i for i ,j in zip(twin_time_interval,val_boolean_mask_series) if j ]
        val_missing_mask_list = [i for i,j in zip(missing_mask_list_twin,val_boolean_mask_series) if j ]
        # Normalize.
        val_x = df_all_dynamic_twin[df_all_dynamic_twin['PID'].isin(patients[val_index])].copy()
        val_x_static = x_static_twin[x_static_twin['PID'].isin(patients[val_index])].copy()
        # Impute missing values and normalize.
        val_x = df_all_dynamic_twin[df_all_dynamic_twin['PID'].isin(patients[val_index])].copy()
        val_x_static = x_static_twin[x_static_twin['PID'].isin(patients[val_index])].copy()
        val_x,val_x_static= forward_fill_pipeline_dynamic_static(val_x,val_x_static, twin_dynamic_median,twin_static_median,twin_static_feature_list,twin_dynamic_feature_list)
        val_x  = normalize_df_with_statistics(val_x, twin_dynamic_feature_list, dynamic_mean, dynamic_std)
        val_x_static = normalize_df_with_statistics(val_x_static, twin_static_feature_list, static_mean, static_std)
        # Normalize y_reg.
        val_y_normalized = normalize_y_reg(val_y, mean_to_use, std_to_use, cap_value)

        val_x_3d_list = []
        for _, group_df in val_x.groupby('PID'):
            sequence_data = group_df[twin_dynamic_feature_list].values.tolist()
            val_x_3d_list.append(sequence_data)
        val_x_static_3d_list = [i for i in val_x_static[twin_static_feature_list].values.tolist()]

        # Test set.
        test_boolean_mask_series = x_static_twin['PID'].isin(patients[test_index])
        test_y_cls=[i for i ,j in zip(twin_y_cls_list,test_boolean_mask_series) if j ]
        test_y_reg=[i for i ,j in zip(twin_y_reg_list,test_boolean_mask_series) if j ]
        test_y=[[[i,j] for i,j in zip(k, l)] for k, l in zip(test_y_cls, test_y_reg)]
        test_pid=[i for i ,j in zip(PID_list,test_boolean_mask_series) if j ]
        test_nan_mask=[i for i ,j in zip(twin_y_nan_mask_list,test_boolean_mask_series) if j ]
        test_time_stamp_list = [[i for i in k] for k,l in zip(twin_timestap_list,test_boolean_mask_series) if l ]
        test_pregnant_week=[[i for i in k] for k,l in zip(twin_pregnant_week,test_boolean_mask_series) if l ]
        test_time_interval = [[i for i in k] for k,l in zip(twin_time_interval,test_boolean_mask_series) if l ]
        test_missing_mask_list = [i for i,j in zip(missing_mask_list_twin,test_boolean_mask_series) if j ]
        # Normalize.
        test_x = df_all_dynamic_twin[df_all_dynamic_twin['PID'].isin(patients[test_index])].copy()
        test_x_static = x_static_twin[x_static_twin['PID'].isin(patients[test_index])].copy()
        test_x, test_x_static = forward_fill_pipeline_dynamic_static(test_x, test_x_static, twin_dynamic_median, twin_static_median, twin_static_feature_list,twin_dynamic_feature_list)
        test_x = normalize_df_with_statistics(test_x, twin_dynamic_feature_list, dynamic_mean, dynamic_std)
        test_x_static = normalize_df_with_statistics(test_x_static, twin_static_feature_list, static_mean, static_std)
        test_y_normalized = normalize_y_reg(test_y, mean_to_use, std_to_use, cap_value)

        test_x_3d_list = []
        for _, group_df in test_x.groupby('PID'):
            sequence_data = group_df[twin_dynamic_feature_list].values.tolist()
            test_x_3d_list.append(sequence_data)
        test_x_static_3d_list = [i for i in test_x_static[twin_static_feature_list].values.tolist()]

        fold_dir_twin = os.path.join(processed_data_path_twin, f'fold_{fold}')
        Path(fold_dir_twin).mkdir(parents=True, exist_ok=True)
        # Generate datasets.
        pd.to_pickle(train_x_3d_list, os.path.join(fold_dir_twin, "train_x.pkl"))
        pd.to_pickle(train_x_static_3d_list, os.path.join(fold_dir_twin, "train_x_static.pkl"))
        pd.to_pickle(train_y_normalized, os.path.join(fold_dir_twin, "train_y.pkl"))
        pd.to_pickle(train_nan_mask, os.path.join(fold_dir_twin, "train_y_nan_mask.pkl"))
        pd.to_pickle(train_pid, os.path.join(fold_dir_twin, "train_pid.pkl"))
        pd.to_pickle(los_info_twin, os.path.join(fold_dir_twin, "los_info.pkl"))
        pd.to_pickle(feature_norm_info, os.path.join(fold_dir_twin, "feature_norm_info.pkl"))
        pd.to_pickle(train_time_interval, os.path.join(fold_dir_twin, "train_time_interval.pkl"))
        pd.to_pickle(train_time_stamp_list, os.path.join(fold_dir_twin, "train_time_stamp.pkl"))
        pd.to_pickle(train_pregnant_week, os.path.join(fold_dir_twin, "train_pregnant_week.pkl"))
        pd.to_pickle(train_missing_mask_list, os.path.join(fold_dir_twin, "train_missing_mask.pkl"))

        pd.to_pickle(val_x_3d_list, os.path.join(fold_dir_twin, "val_x.pkl"))
        pd.to_pickle(val_x_static_3d_list, os.path.join(fold_dir_twin, "val_x_static.pkl"))
        pd.to_pickle(val_y_normalized, os.path.join(fold_dir_twin, "val_y.pkl"))
        pd.to_pickle(val_nan_mask, os.path.join(fold_dir_twin, "val_y_nan_mask.pkl"))
        pd.to_pickle(val_pid, os.path.join(fold_dir_twin, "val_pid.pkl"))
        pd.to_pickle(val_time_interval, os.path.join(fold_dir_twin, "val_time_interval.pkl"))
        pd.to_pickle(val_time_stamp_list, os.path.join(fold_dir_twin, "val_time_stamp.pkl"))
        pd.to_pickle(val_pregnant_week, os.path.join(fold_dir_twin, "val_pregnant_week.pkl"))
        pd.to_pickle(val_missing_mask_list, os.path.join(fold_dir_twin, "val_missing_mask.pkl"))

        pd.to_pickle(test_x_3d_list, os.path.join(fold_dir_twin, "test_x.pkl"))
        pd.to_pickle(test_x_static_3d_list, os.path.join(fold_dir_twin, "test_x_static.pkl"))
        pd.to_pickle(test_y_normalized, os.path.join(fold_dir_twin, "test_y.pkl"))
        pd.to_pickle(test_nan_mask, os.path.join(fold_dir_twin, "test_y_nan_mask.pkl"))
        pd.to_pickle(test_pid, os.path.join(fold_dir_twin, "test_pid.pkl"))
        pd.to_pickle(test_time_stamp_list, os.path.join(fold_dir_twin, "test_time_stamp.pkl"))
        pd.to_pickle(test_time_interval, os.path.join(fold_dir_twin, "test_time_interval.pkl"))
        pd.to_pickle(test_missing_mask_list, os.path.join(fold_dir_twin, "test_missing_mask.pkl"))
        pd.to_pickle(test_pregnant_week, os.path.join(fold_dir_twin, "test_pregnant_week.pkl"))
        logger_twin.info(f'双胎第{fold}折数据集生成完成！')
        logger_twin.info(f'双胎静态特征为:{twin_static_feature_list}')
        logger_twin.info(f'双胎动态特征为:{twin_dynamic_feature_list}')


        max_time_series_length = max([len(i) for _,i  in train_x.groupby('PID')])
        max_time_series_length_1 = max([len(i) for _,i in val_x.groupby('PID')])
        max_time_series_length_2 = max([len(i) for _,i in test_x.groupby('PID')])

        logger_twin.info(f'双胎第{fold}折训练集里最长时间序列长度:{max_time_series_length}')
        logger_twin.info(f'双胎第{fold}折验证集里最长时间序列长度:{max_time_series_length_1}')
        logger_twin.info(f'双胎第{fold}折测试集里最长时间序列长度:{max_time_series_length_2}')
        logger_twin.info(f'双胎第{fold}折实验室特征维度:{len(val_x_3d_list[0][0])}')
        logger_twin.info(f'双胎第{fold}折人口统计特征维度:{len(val_x_static_3d_list[0])}')
