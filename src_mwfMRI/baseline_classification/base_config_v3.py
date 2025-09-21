import os
import numpy as np


# c for the nested cV
# [SVC-C，], L1-select-C
C_LIST = [
    [[0.1,1,5,10],0.1],[[0.1,1,5,10],1],[[0.1,1,5,10],5],[[0.1,1,5,10],10]
]

Tmap_GRAY_MASK = '/media/storage-ssd/fMRI/useful_language_masks/new_resample_mask_MNI_gray_matter.nii'
# paths and four kinds of t-maps
LanA_MASK_PATH_05 ='/media/storage-ssd/fMRI/useful_language_masks/resampled_LanA_n806_intensity0.5.nii'
LanA_MASK_PATH_04 ='/media/storage-ssd/fMRI/useful_language_masks/resampled_LanA_n806_intensity0.4.nii'
LanA_MASK_PATH_01 ='/media/storage-ssd/fMRI/useful_language_masks/resampled_LanA_n806_intensity0.1.nii'

INPUT_DATA_DIR = '/media/storage-ssd/fMRI'
Speech_vs_Silence_TMAPS_DIR = os.path.join(INPUT_DATA_DIR,'20231006/MovieTask_Level2_Analysis/Speech_vs_Silence')
Speech_vs_Silence_MASK_PATH = '/media/storage-ssd/fMRI/useful_language_masks/Mask_speech_vs_silence_FWE05.nii'



#path of code
SRC_PATH ='./baseline_classification'

LABEL_PATH = os.path.join(SRC_PATH, 'MRI_Subjects_MoCA_NCD_update.csv')
SAVE_FEATURE_DIR = os.path.join(SRC_PATH, 'data/all_features')
SAVE_RESULT_DIR = os.path.join(SRC_PATH, 'result/Subjects_MoCA_NCD_update_results')
FIG_PATH = os.path.join(SRC_PATH, 'corr_fig')


BNA_index_Hippocampus = [215,216,217,218]
BNA_index_parahippocampal = [109,110,111,112,113,114,115,116,117,118,119,120]


# cortical areas
ROI_VCSF_PATH = '/media/storage-ssd/fMRI/20231006/Anatomy (copy)/t1_images_whole_brain_rois/ROI_volume/ROI_BN_Atlas_246_1mm_Vcsf.csv'
ROI_VGM_PATH = '/media/storage-ssd/fMRI/20231006/Anatomy (copy)/t1_images_whole_brain_rois/ROI_volume/ROI_BN_Atlas_246_1mm_Vgm.csv'
ROI_VWM_PATH = '/media/storage-ssd/fMRI/20231006/Anatomy (copy)/t1_images_whole_brain_rois/ROI_volume/ROI_BN_Atlas_246_1mm_Vwm.csv'

# subcortical ROIs
ROI_SUB_VCSF_PATH = '/media/storage-ssd/fMRI/20231006/Anatomy (copy)/t1_images_whole_brain_rois/ROI_volume/ROI_BN_Atlas_246_1mm_Vcsf.csv'
ROI_SUB_VGM_PATH = '/media/storage-ssd/fMRI/20231006/Anatomy (copy)/t1_images_whole_brain_rois/ROI_volume/ROI_BN_Atlas_246_1mm_Vgm.csv'
ROI_SUB_VWM_PATH = '/media/storage-ssd/fMRI/20231006/Anatomy (copy)/t1_images_whole_brain_rois/ROI_volume/ROI_BN_Atlas_246_1mm_Vwm.csv'

# Cerebellum ROIs
ROI_SUIT_VCSF_PATH = '/media/storage-ssd/fMRI/20231006/Anatomy (copy)/t1_images_whole_brain_rois/ROI_volume/ROI_suit_roi_Vcsf.csv'
ROI_SUIT_VGM_PATH = '/media/storage-ssd/fMRI/20231006/Anatomy (copy)/t1_images_whole_brain_rois/ROI_volume/ROI_suit_roi_Vgm.csv'
ROI_SUIT_VWM_PATH = '/media/storage-ssd/fMRI/20231006/Anatomy (copy)/t1_images_whole_brain_rois/ROI_volume/ROI_suit_roi_Vwm.csv'

# Path of ROI-FC features
ROI_FC_PATH = '/media/storage-ssd/fMRI/fMRIRemoteStorage/Resting_State_fMRI/Functional_Connectivity_Results/ROISignals_FunImgRglobalCWSF' #ROICorrelation_FisherZ_TBS*.txt, 161*161



# Path of Seed-FC features
Theory_seed_FC_PATH = '/media/storage-ssd/fMRI/fMRIRemoteStorage/Resting_State_fMRI/SeedAnalysis_Results/TheoryDrivenROIs_FC' # contain 7 networks

# path of ALFF features

ALFF_PATH = '/media/storage-ssd/fMRI/fMRIRemoteStorage/Resting_State_fMRI/ALFF_REHO_LargeSmooth_RESULTS/ALFF_FunImgRglobalCWD' 

fALFF_PATH = '/media/storage-ssd/fMRI/fMRIRemoteStorage/Resting_State_fMRI/ALFF_REHO_RESULTS/fALFF_FunImgRglobalCWS' 
ALFF_MNI_GRAY_MATTER_MASK = '/media/storage-ssd/fMRI/useful_language_masks/ALFF_mask_MNI_gray_matter.nii'


# path of ReHo features
ReHo_PATH = '/media/storage-ssd/fMRI/fMRIRemoteStorage/Resting_State_fMRI/ALFF_REHO_RESULTS/ReHo_FunImgRglobalCWF' 
ReHo_MNI_GRAY_MATTER_MASK = '/media/storage-ssd/fMRI/useful_language_masks/ReHo_mask_MNI_gray_matter.nii'