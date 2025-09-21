import numpy as np 
from tqdm import tqdm
import sys
sys.path.append('..')

import base_config_v3
from sklearn.model_selection import StratifiedShuffleSplit,StratifiedKFold,LeaveOneOut,RepeatedStratifiedKFold
from sklearn.model_selection import cross_validate
from sklearn.feature_selection import SelectFromModel
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC, SVC
from sklearn.linear_model import LogisticRegression,Lasso
from sklearn.naive_bayes import GaussianNB
import pandas as pd 
import os
import argparse
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier,VotingClassifier
from collections import Counter
from sklearn import manifold
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import pearsonr
from sklearn.metrics import roc_curve,auc
from joblib import Parallel,delayed

import basic_funs_v3


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type = str, required = True)
    parser.add_argument("--label_type", type = str, required = True)
    parser.add_argument("--scaler_type", type = str, required = True)
    parser.add_argument("--feature_select", action='store_true')
    parser.add_argument("--l1_select", action='store_true')
    parser.add_argument("--save_index", action='store_true')
    parser.add_argument("--permutation", action='store_true')
    parser.add_argument("--random_speech_tmap", action='store_true')

    parser.add_argument("--continue_num", type = int, required = False, default=0)
    parser.add_argument("--fsthreshold", type = float, required = True)
    parser.add_argument("--test_proportion", type = float, required = True)

    parser.add_argument('--demogra',action='store_true')
    parser.add_argument('--base_moca',action='store_true')
    parser.add_argument('--base_moca_mini',action='store_true')

    parser.add_argument('--tmaps',action='store_true')
    parser.add_argument('--tmap_speech_silence',action='store_true')
    

    parser.add_argument('--rois_non_speech_expert',action='store_true')
    parser.add_argument('--rois_speech_mask',action='store_true')
    parser.add_argument('--rois_whole',action='store_true')

    parser.add_argument('--AAL_FC',action='store_true')
    parser.add_argument('--ALFF',action='store_true')
    parser.add_argument('--fALFF',action='store_true')
    parser.add_argument('--ReHo',action='store_true')
    parser.add_argument('--ICA_FC',action='store_true')
    parser.add_argument('--ICA_FC_part',action='store_true')

    args = parser.parse_args()
    print(args.label_type)

    # [First, get the feature names that requested by the commands]
    feature_str = basic_funs_v3.check_feature_input(args)
    if feature_str=='':
        print('no feature is defined, plsease input at least one feature name.')
        exit(0)
    else: 
        feature_str= '_' + args.label_type + feature_str
        print('The features are being processed are:',feature_str)

    
    # [Second, prepare the features and input args]
    save_npz_base_path=base_config_v3.SAVE_FEATURE_DIR
    save_npz_path=save_npz_base_path+'/'+'baseline_features.npz'
    

    feature_dict = basic_funs_v3.load_feature(save_npz_path,args,base_config_v3)
    label_list= feature_dict['score_label']
    Pearson_corr_label =  feature_dict['raw_score']
    id_list =  feature_dict['id_list']
    
    

    ##### setup nested cross validataion ##########
 
    cv_outer = RepeatedStratifiedKFold(n_splits=10, n_repeats=10,random_state=0)
    cv_inner = StratifiedKFold(n_splits=5,shuffle=True,random_state=0)

    # [Third, get ready the saving dir]
    result_dir = base_config_v3.SAVE_RESULT_DIR + '/nested_cv_v3/'+feature_str
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    
    # [Forth, start nested cv for hyper-parameters selection and save the AUC results (csvfile_inner & csvfile_outer) within this function]
    basic_funs_v3.nested_cv_fun(args,feature_str,cv_outer,cv_inner,Pearson_corr_label,label_list,id_list,feature_dict,base_config_v3,result_dir)

    
    