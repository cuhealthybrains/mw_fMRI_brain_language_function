import nibabel as nib
import matplotlib.pyplot as plt
from nilearn import image
from nilearn import plotting
from nilearn import datasets
from nilearn.maskers import NiftiMasker
import os
import numpy as np 
import base_config_v3 as base_config
from tqdm import tqdm
import seaborn
from mpl_toolkits.mplot3d import Axes3D
import argparse
from glob import glob
from nilearn.plotting import plot_stat_map, show,plot_glass_brain

def load_ICA_FC_features(subject_ICA_FC_path):
    subject_ID=subject_ICA_FC_path.split('/')[-1].split('_')[0]
    correlation_matrix = np.load(subject_ICA_FC_path,allow_pickle = True)['correlation_matrix']
    partial_correlation_matrix = np.load(subject_ICA_FC_path,allow_pickle = True)['partial_correlation_matrix']

    flatten_correlation_feature = correlation_matrix[np.triu_indices(correlation_matrix.shape[0], k = 1)]
    flatten_partial_correlation_feature = partial_correlation_matrix[np.triu_indices(partial_correlation_matrix.shape[0], k = 1)]
    
    return subject_ID,flatten_correlation_feature,flatten_partial_correlation_feature

def extract_upper_triangular(txt_matric_path,size):
    a = np.loadtxt(txt_matric_path,dtype=float)
    return a[np.triu_indices(size, k = 1)]

def load_FC_extract(FC_txt_path):
    FC_txt_path_list = glob(FC_txt_path+'/ROICorrelation_FisherZ_TBS*.txt', recursive = True)
    
    FC_dict = {}
    for FC_txt_path in FC_txt_path_list:
        subject_id = FC_txt_path.split('/')[-1].split('.')[0].split('_')[-1]
        features_float = extract_upper_triangular(FC_txt_path,size=116)
        FC_dict[subject_id]=np.array(features_float) 
    
    return FC_dict

def ALFF_feature_extract(ALFF_path):

    mask_path=base_config.ALFF_MNI_GRAY_MATTER_MASK

    binary_mask = image.math_img('i1 > 0.9', i1=mask_path)
    masker = NiftiMasker(binary_mask,smoothing_fwhm=6.0)
    ALFF_feature = masker.fit_transform(ALFF_path)[0]
    
    return ALFF_feature

def ReHo_feature_extract(ReHo_path):

    mask_path=base_config.ReHo_MNI_GRAY_MATTER_MASK
    binary_mask = image.math_img('i1 > 0.9', i1=mask_path)
    masker = NiftiMasker(binary_mask,smoothing_fwhm=5.0)
    ReHo_feature = masker.fit_transform(ReHo_path)[0]
    
    return ReHo_feature

def unit_hk_moca_16th_label(subject_moca_score,subject_age,subject_edu):
    if subject_age <= 69:
        if subject_edu >= 0 and subject_edu <= 3:
            if subject_moca_score >= 17.0:
                unit_hk_moca_label = 0
            else:
                unit_hk_moca_label = 1
            
        elif subject_edu >= 4 and subject_edu <= 6:
            if subject_moca_score >= 19.0:
                unit_hk_moca_label = 0
            else:
                unit_hk_moca_label = 1

        elif subject_edu >= 7 and subject_edu <= 9:
            if subject_moca_score >= 21.0:
                unit_hk_moca_label = 0
            else:
                unit_hk_moca_label = 1

        elif subject_edu >= 10 and subject_edu <= 12:
            if subject_moca_score >= 22.0:
                unit_hk_moca_label = 0
            else:
                unit_hk_moca_label = 1

        elif subject_edu > 12:
            if subject_moca_score >= 25.0:
                unit_hk_moca_label = 0
            else:
                unit_hk_moca_label = 1


    elif subject_age >= 70 and subject_age <= 79:
        
        if subject_edu >= 0 and subject_edu <= 3:
            if subject_moca_score >= 15.0:
                unit_hk_moca_label = 0
            else:
                unit_hk_moca_label = 1
            
        elif subject_edu >= 4 and subject_edu <= 6:
            if subject_moca_score >= 18.0:
                unit_hk_moca_label = 0
            else:
                unit_hk_moca_label = 1

        elif subject_edu >= 7 and subject_edu <= 9:
            if subject_moca_score >= 20.0:
                unit_hk_moca_label = 0
            else:
                unit_hk_moca_label = 1

        elif subject_edu >= 10 and subject_edu <= 12:
            if subject_moca_score >= 22.0:
                unit_hk_moca_label = 0
            else:
                unit_hk_moca_label = 1

        elif subject_edu > 12:
            if subject_moca_score >= 22.0:
                unit_hk_moca_label = 0
            else:
                unit_hk_moca_label = 1

    elif subject_age >= 80:
        if subject_edu >= 0 and subject_edu <= 6:
            if subject_moca_score >= 13.0:
                unit_hk_moca_label = 0
            else:
                unit_hk_moca_label = 1
            
        elif subject_edu > 6:
            if subject_moca_score >= 17.0:
                unit_hk_moca_label = 0
            else:
                unit_hk_moca_label = 1

    return unit_hk_moca_label

def tmap_feature_extract(tmaps_paths_dict):
    mask_paths_dict={'Speech_vs_Silence':base_config.Speech_vs_Silence_MASK_PATH}

    tmap_feature_dict={}
    for temp_key in tmaps_paths_dict.keys():
        mask_path=mask_paths_dict[temp_key]
        binary_mask = image.math_img('i1 > 0.9', i1=mask_path)
        masker = NiftiMasker(binary_mask)
        tmap_feature_dict[temp_key]= masker.fit_transform(tmaps_paths_dict[temp_key])[0]
        
    return tmap_feature_dict



def load_roi_volume_feature(csv_path):
    roi_records=np.loadtxt(csv_path,delimiter=',',dtype=str,skiprows=1)
    roi_dict={}
    for row in roi_records:
        subject_id=row[0].split('_')[0]
        features=list(row[1:])
        features_float=[float(num) for num in features]
        del features
        roi_dict[subject_id]=np.array(features_float) 
    
    return roi_dict

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--percentile_within_group", type = int, required = False,default=50)
    parser.add_argument("--label", type = str, required = True) 
    args = parser.parse_args()

    # load roi volume size (1000,) into the dict
    roi_vcsf_feature_dict=load_roi_volume_feature(base_config.ROI_VCSF_PATH)
    roi_vgm_feature_dict=load_roi_volume_feature(base_config.ROI_VGM_PATH)
    roi_vwm_feature_dict=load_roi_volume_feature(base_config.ROI_VWM_PATH)
    assert len(roi_vcsf_feature_dict)==len(roi_vgm_feature_dict) and len(roi_vwm_feature_dict)==len(roi_vgm_feature_dict),\
        'the num of subjects for roi volume features are not equal, please check.'

    roi_sub_vcsf_feature_dict=load_roi_volume_feature(base_config.ROI_SUB_VCSF_PATH)
    roi_sub_vgm_feature_dict=load_roi_volume_feature(base_config.ROI_SUB_VGM_PATH)
    roi_sub_vwm_feature_dict=load_roi_volume_feature(base_config.ROI_SUB_VWM_PATH)
    assert len(roi_sub_vcsf_feature_dict)==len(roi_sub_vgm_feature_dict) and len(roi_sub_vwm_feature_dict)==len(roi_sub_vgm_feature_dict),\
        'the num of subjects for roi sub volume features are not equal, please check.'

    roi_suit_vcsf_feature_dict=load_roi_volume_feature(base_config.ROI_SUIT_VCSF_PATH)
    roi_suit_vgm_feature_dict=load_roi_volume_feature(base_config.ROI_SUIT_VGM_PATH)
    roi_suit_vwm_feature_dict=load_roi_volume_feature(base_config.ROI_SUIT_VWM_PATH)
    assert len(roi_suit_vcsf_feature_dict)==len(roi_suit_vgm_feature_dict) and len(roi_suit_vwm_feature_dict)==len(roi_suit_vgm_feature_dict),\
        'the num of subjects for roi suit volume features are not equal, please check.'

    AAL_FC_dict = load_FC_extract(FC_txt_path = base_config.ROI_FC_PATH)

    # load the subject info and condition 
    subjects_records=np.loadtxt(base_config.LABEL_PATH,delimiter=',',dtype=str,skiprows=1)

    id_list=[]
    age_list=[]
    edu_list=[]
    gender_list=[]
    base_moca_score=[]
    base_moca_score_mini=[]
    base_condition_list=[]

    one_year_follow_moca_mini_score=[]
    two_year_follow_condition_list=[]
    two_year_follow_moca_full_list=[]
    two_year_ratio_change_list=[]

    tmap_speech_silence_feature_list=[]
    

    roi_vcsf_feature_list=[]
    roi_vgm_feature_list=[]
    roi_vwm_feature_list=[]

    roi_sub_vcsf_feature_list=[]
    roi_sub_vgm_feature_list=[]
    roi_sub_vwm_feature_list=[]

    roi_suit_vcsf_feature_list=[]
    roi_suit_vgm_feature_list=[]
    roi_suit_vwm_feature_list=[]

    AAL_FC_feature_list = []
    ALFF_feature_list = []
    fALFF_feature_list = []
    ReHo_feature_list = []
    ICA_FC_feature_list = []
    ICA_FC_particical_list = []
    
    missing_id=[]
    # these subjects' fmri signals are not well aligned or head-movement are large
    noisy_subject=['TBS0821','TBS0289','TBS1100','TBS0145','TBS0809','TBS0873']
    head_motion_rsfMRI = ['TBS0273','TBS0341','TBS0430','TBSS0821','TBS1000','TBS0336']

    print('Extracting features now:')
    for subject in tqdm(subjects_records):
        
        tmap_speech_silence_path = base_config.Speech_vs_Silence_TMAPS_DIR +'/'+ subject[0]+ '_spmT_0015.nii'
        

        ALFF_feature_path = base_config.ALFF_PATH +'/'+ 'mALFFMap_' + subject[0] + '.nii'
        fALFF_feature_path = base_config.fALFF_PATH +'/'+ 'mfALFFMap_' + subject[0] + '.nii'
        ReHo_feature_path = base_config.ReHo_PATH +'/'+ 'mReHoMap_' + subject[0] + '.nii'

        ICA_FC_feature_path = '/media/storage-ssd/fMRI/fMRIRemoteStorage/Resting_State_fMRI/ICA/wyj_nilearn/'+subject[0]+'_ICA_MultiNiftiMapsMasker_wo_regions20.npz'

        tmaps_paths_dict={'Speech_vs_Silence':tmap_speech_silence_path}
        tmaps_exist = os.path.exists(tmaps_paths_dict['Speech_vs_Silence'])
        
        roi_volume_exist = subject[0] in roi_vcsf_feature_dict.keys() and subject[0] in roi_vgm_feature_dict.keys() \
            and subject[0] in roi_vwm_feature_dict.keys() \
            and subject[0] in roi_sub_vcsf_feature_dict.keys() and subject[0] in roi_sub_vgm_feature_dict.keys() \
            and subject[0] in roi_sub_vwm_feature_dict.keys() \
            and subject[0] in roi_suit_vcsf_feature_dict.keys() and subject[0] in roi_suit_vgm_feature_dict.keys() \
            and subject[0] in roi_suit_vwm_feature_dict.keys()
        
        FC_feature_exit = subject[0] in AAL_FC_dict.keys()
        ALFF_exist = os.path.exists(ALFF_feature_path)
        ICA_FC_feature_exit = os.path.exists(ICA_FC_feature_path)
        
        
        if args.label == 'two_follow_condition': 
            condition = tmaps_exist and roi_volume_exist and FC_feature_exit and ALFF_exist and ICA_FC_feature_exit and subject[0] not in noisy_subject and subject[6] != 'NA' and subject[9] != 'NA'
        elif args.label == 'two_follow_score_full':
            condition = tmaps_exist and roi_volume_exist and FC_feature_exit and ALFF_exist and ICA_FC_feature_exit and subject[0] not in noisy_subject and subject[6] != 'NA' and subject[10] != 'NA'
        elif args.label == 'two_follow_ratio_change':
            condition = tmaps_exist and roi_volume_exist and FC_feature_exit and ALFF_exist and ICA_FC_feature_exit and subject[0] not in noisy_subject and subject[6] != 'NA' and subject[12] != 'NA' 

        
        if condition:
            
            # the t-map features for subject
            # calculate the tmap feature with different brain masks
            tmap_feature_dict = tmap_feature_extract(tmaps_paths_dict)
            tmap_speech_silence_feature_list.append(tmap_feature_dict['Speech_vs_Silence'])
            

            # FC features
            AAL_FC_feature_list.append( AAL_FC_dict[subject[0]])
            ALFF_feature_list.append(ALFF_feature_extract(ALFF_feature_path))
            fALFF_feature_list.append(ALFF_feature_extract(fALFF_feature_path))
            ReHo_feature_list.append(ReHo_feature_extract(ReHo_feature_path))

            subject_ID, flatten_correlation_feature, flatten_partial_correlation_feature =load_ICA_FC_features(ICA_FC_feature_path)
            assert subject_ID ==subject[0], 'subject is not the same'

            ICA_FC_feature_list.append(flatten_correlation_feature)
            ICA_FC_particical_list.append(flatten_partial_correlation_feature)
            
            # demographics features
            id_list.append(subject[0])
            age_list.append(int(subject[3]))
            edu_list.append(int(subject[4]))
            if subject[2]=='F': gender=0
            else: gender=1
            gender_list.append(gender)

            # moca score and condition features
            base_moca_score.append(float(subject[6]))
            base_moca_score_mini.append(float(subject[7]))

            if args.label == 'one_follow_score_mini':
                one_year_follow_moca_mini_score.append(float(subject[8]))
            elif args.label == 'two_follow_score_full':
                two_year_follow_moca_full_list.append(float(subject[10]))
            elif args.label == 'two_follow_condition': 
                two_year_follow_condition_list.append(subject[9])
            elif args.label == 'two_follow_ratio_change': 
                two_year_ratio_change_list.append(float(subject[12]))

            # roi volume features
            roi_vcsf_feature_list.append(roi_vcsf_feature_dict[subject[0]])
            roi_vgm_feature_list.append(roi_vgm_feature_dict[subject[0]])
            roi_vwm_feature_list.append(roi_vwm_feature_dict[subject[0]])

            roi_sub_vcsf_feature_list.append(roi_sub_vcsf_feature_dict[subject[0]])
            roi_sub_vgm_feature_list.append(roi_sub_vgm_feature_dict[subject[0]])
            roi_sub_vwm_feature_list.append(roi_sub_vwm_feature_dict[subject[0]])

            roi_suit_vcsf_feature_list.append(roi_suit_vcsf_feature_dict[subject[0]])
            roi_suit_vgm_feature_list.append(roi_suit_vgm_feature_dict[subject[0]])
            roi_suit_vwm_feature_list.append(roi_suit_vwm_feature_dict[subject[0]])

            
        else:
            missing_id.append(subject[0])

    assert len(roi_vcsf_feature_list)==len(tmap_speech_silence_feature_list), 'feature len not equal'


    ###### set labels ######
    

    if args.label == 'two_follow_score_full':
        # use moca_hk -- 16th percentile 
        two_year_moca_full_hk_percentile_label=[]
        for index, two_year_moca_full in enumerate(two_year_follow_moca_full_list):
            two_year_moca_full_hk_percentile_label.append(unit_hk_moca_16th_label(two_year_moca_full,age_list[index],edu_list[index]))
        
        # use two year moca full score -- median 
        two_year_follow_moca_label=[]
        two_follow_moca_line=np.percentile(two_year_follow_moca_full_list,args.percentile_within_group)

        
        for two_follow_moca in two_year_follow_moca_full_list:
            if two_follow_moca <= two_follow_moca_line:
                two_year_follow_moca_label.append(1)
            else:
                two_year_follow_moca_label.append(0)

        save_npz_base_path=base_config.SAVE_FEATURE_DIR
        save_npz_path=save_npz_base_path+'/'+'baseline_features'

        if not os.path.exists(save_npz_base_path):
                os.makedirs(save_npz_base_path)
        print('[The dir that saves features is {0}]'.format(save_npz_base_path))

        np.savez(save_npz_path,\
                tmap_speech_silence_feature_list = tmap_speech_silence_feature_list,\
                
                
                AAL_FC_feature_list = AAL_FC_feature_list,\
                ALFF_feature_list = ALFF_feature_list,\
                fALFF_feature_list = fALFF_feature_list,\
                ICA_FC_feature_list = ICA_FC_feature_list,\
                ICA_FC_particical_list = ICA_FC_particical_list,\

                id_list = id_list,age_list = age_list,edu_list = edu_list,gender_list = gender_list,\
                base_moca_score = base_moca_score,base_moca_score_mini = base_moca_score_mini,\
                
                roi_vcsf_feature_list = roi_vcsf_feature_list,\
                roi_vgm_feature_list = roi_vgm_feature_list,\
                roi_vwm_feature_list = roi_vwm_feature_list, \
                roi_sub_vcsf_feature_list = roi_sub_vcsf_feature_list,\
                roi_sub_vgm_feature_list = roi_sub_vgm_feature_list,\
                roi_sub_vwm_feature_list = roi_sub_vwm_feature_list, \

                roi_suit_vcsf_feature_list = roi_suit_vcsf_feature_list,\
                roi_suit_vgm_feature_list = roi_suit_vgm_feature_list,\
                roi_suit_vwm_feature_list = roi_suit_vwm_feature_list, \

                two_year_moca_full_hk_percentile_label=two_year_moca_full_hk_percentile_label,\
                two_year_follow_moca_label=two_year_follow_moca_label,\
                two_year_follow_moca_full_list = two_year_follow_moca_full_list) 
        
    elif args.label == 'two_follow_ratio_change':
        
        #  two year moca full score -- median
        two_year_follow_ratio_change_label=[]
        two_follow_ratio_change_line=1.0 

        
        for two_follow_ratio_change in two_year_ratio_change_list:
            if  two_follow_ratio_change <= two_follow_ratio_change_line:
                two_year_follow_ratio_change_label.append(1)
            else:
                two_year_follow_ratio_change_label.append(0)

        save_npz_base_path=base_config.SAVE_FEATURE_DIR
        save_npz_path=save_npz_base_path+'/'+'baseline_features'

        if not os.path.exists(save_npz_base_path):
                os.makedirs(save_npz_base_path)
        print('[The dir that saves features is {0}]'.format(save_npz_base_path))

        np.savez(save_npz_path,\
                tmap_speech_silence_feature_list = tmap_speech_silence_feature_list,\
                
                AAL_FC_feature_list = AAL_FC_feature_list,\
                ALFF_feature_list = ALFF_feature_list,\
                fALFF_feature_list = fALFF_feature_list,\
                ReHo_feature_list = ReHo_feature_list,\
                ICA_FC_feature_list = ICA_FC_feature_list,\
                ICA_FC_particical_list = ICA_FC_particical_list,\

                id_list = id_list,age_list = age_list,edu_list = edu_list,gender_list = gender_list,\
                base_moca_score = base_moca_score,base_moca_score_mini = base_moca_score_mini,\
                
                roi_vcsf_feature_list = roi_vcsf_feature_list,\
                roi_vgm_feature_list = roi_vgm_feature_list,\
                roi_vwm_feature_list = roi_vwm_feature_list, \
                roi_sub_vcsf_feature_list = roi_sub_vcsf_feature_list,\
                roi_sub_vgm_feature_list = roi_sub_vgm_feature_list,\
                roi_sub_vwm_feature_list = roi_sub_vwm_feature_list, \

                roi_suit_vcsf_feature_list = roi_suit_vcsf_feature_list,\
                roi_suit_vgm_feature_list = roi_suit_vgm_feature_list,\
                roi_suit_vwm_feature_list = roi_suit_vwm_feature_list, \
                    
                two_year_ratio_change_list = two_year_ratio_change_list,\
                two_year_follow_ratio_change_label=two_year_follow_ratio_change_label) 

    print('[Feature extraction is done.] with', args.label)
    print('[The number of exist tmaps of subjects is {0}]'.format(len(id_list)))
    print('Tmaps or ROI volume for the following subjects are missing:', missing_id) 
    print('[Saved the features done!]')

