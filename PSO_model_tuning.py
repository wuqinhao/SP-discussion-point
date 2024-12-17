import pickle
import time

import pandas as pd
import numpy as np
from sklearn import svm
from sklearn import model_selection
import random
import matplotlib.pyplot as plt
import numpy as np
from sklearn import svm
from sklearn import model_selection
import numpy.random as rd
import matplotlib.pyplot as plt
import pandas as pd
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import sklearn.model_selection as ms
import xgboost as xgb
import statsmodels.tools.eval_measures as em
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import KFold
## 1.加载数据
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import ExtraTreesRegressor
from tqdm import tqdm
import os
import itertools

from sklearn.metrics import mean_squared_error
import scipy as sp

max_count = 300

def load_data():
    '''导入训练数据
    
    with open(rf"I:/样本数据_非60m点/pickle/labels_all_{max_count}.pkl", "rb") as f:
        labels = pickle.load(f)
    with open(rf"I:/样本数据_非60m点/pickle/features_all_{max_count}.pkl", "rb") as f:
        features = pickle.load(f)'''
    data = pd.read_csv(r'D:\Backup_QWu\Ensemble_experiment\fenxi.csv',encoding="utf-8_sig")
    data = data.fillna(data.mean()) # 填充均值
    features = data.iloc[:,3:36]
    labels = data.iloc[:,196]
    X = features
    y = labels

    return X, y


## 2. PSO优化算法
class PSO(object):
    def __init__(self, particle_num, particle_dim, iter_num, c1, c2, w, max_value, min_value):
        '''参数初始化
        particle_num(int):粒子群的粒子数量
        particle_dim(int):粒子维度，对应待寻优参数的个数
        iter_num(int):最大迭代次数
        c1(float):局部学习因子，表示粒子移动到该粒子历史最优位置(pbest)的加速项的权重
        c2(float):全局学习因子，表示粒子移动到所有粒子最优位置(gbest)的加速项的权重
        w(float):惯性因子，表示粒子之前运动方向在本次方向上的惯性
        max_value(float):参数的最大值
        min_value(float):参数的最小值
        '''
        self.particle_num = particle_num
        self.particle_dim = particle_dim
        self.iter_num = iter_num
        self.c1 = c1  ##通常设为2.0
        self.c2 = c2  ##通常设为2.0
        self.w = w
        self.max_value = max_value
        self.min_value = min_value
        self.gbest_parameter = []
        self.gbest_value = []

    ### 2.1 粒子群初始化
    def swarm_origin(self):
        '''粒子群初始化
        input:self(object):PSO类
        output:particle_loc(list):粒子群位置列表
               particle_dir(list):粒子群方向列表
        '''
        particle_loc = []
        particle_dir = []
        for i in range(self.particle_num):
            tmp1 = []
            tmp2 = []
            for j in range(self.particle_dim):
                a = random.random()
                b = random.random()
                tmp1.append(a * (self.max_value - self.min_value) + self.min_value)
                tmp2.append(b)
            particle_loc.append(tmp1)
            particle_dir.append(tmp2)

        return particle_loc, particle_dir

## 2.2 计算适应度函数数值列表;初始化pbest_parameters和gbest_parameter
    def fitness(self, particle_loc):
        '''计算适应度函数值
        input:self(object):PSO类
              particle_loc(list):粒子群位置列表
        output:fitness_value(list):适应度函数值列表
        '''
        fitness_value = []
        ### 1.适应度函数为RBF_SVM的3_fold交叉校验平均值
        for i in range(self.particle_num):
            #print(f"particle_loc 0 {particle_loc[i][0]} particle_loc 1 {particle_loc[i][1]}")
            #print(f"particle_loc 2 {particle_loc[i][2]} particle_loc 3 {particle_loc[i][3]}")
            '''
            model = XGBRegressor(n_estimators = int(particle_loc[i][0]),
                                   #learning_rate= particle_loc[i][1]/100,     
                                   learning_rate= 0.01,
                                   max_depth= 20, 
                                   #min_child_weight = particle_loc[i][2], 
                                   #gamma = particle_loc[i][2]*10, 
                    subsample = 1, colsample_bytree = 0.75, 
                    seed = 27)'''
            model1 = RandomForestRegressor(n_estimators=int(particle_loc[i][0]), 
                                           #max_features=int(particle_loc[i][1]),
                                           n_jobs=-1, verbose=0)
            #model2 = XGBRegressor(n_estimators = int(particle_loc[i][1]),
                                   #learning_rate= particle_loc[i][1]/100,     
                                   #learning_rate= 0.01,
                                   #max_depth= 20,   
                                   #min_child_weight = particle_loc[i][2], 
                                   #gamma = particle_loc[i][2]*10, 
            #                       seed = 27)
            # model3 = LGBMRegressor(n_estimators=int(particle_loc[i][2]), 
            #                        min_data_in_bin=1,
            #                        #min_data_in_leaf=1,
            #                        verbose = -1)
            #model4 = ExtraTreesRegressor(n_estimators=int(particle_loc[i][3]), 
            #                              bootstrap = False,
            #                              random_state=10, verbose=0)
            #model : LightGBM, AdaBoost, CATBoost
            # rbf_svm = svm.SVC(kernel='rbf', C=particle_loc[i][0], gamma=particle_loc[i][1])
            
            skf = KFold(n_splits=5, random_state=25, shuffle=True)
            #training_data, testing_data = train_test_split(df, test_size=0.2, random_state=25)
            #modelrms1 = []
            #modelrms2 = []
            #modelrms3 = []
            #modelrms4 = []
            modelrho = []
            cv_scores = []
            for i, (train_index, test_index) in enumerate(skf.split(trainX, trainY)):
                #print(i)
                if i != 0 :
                    break
                xtrain = trainX.loc[train_index,:]
                xtest = trainX.loc[test_index,:]
                ytrain = trainY.loc[train_index,]
                ytest = trainY.loc[test_index,]
                model1.fit(xtrain,ytrain)
                #model2.fit(xtrain,ytrain)
                #model3.fit(xtrain,ytrain)
                #model4.fit(xtrain,ytrain)

                pred1 = model1.predict(xtest)
                #pred2 = model2.predict(xtest)
                #pred3 = model3.predict(xtest)
                #pred4 = model4.predict(xtest)

                #rmse1 = mean_squared_error(ytest, pred1, squared=False)
                #rmse2 = mean_squared_error(ytest, pred2, squared=False)
                #rmse3 = mean_squared_error(ytest, pred3, squared=False)
                #rmse4 = mean_squared_error(ytest, pred4, squared=False)
                
                '''modelrms1.append(rmse1)
                modelrms2.append(rmse2)
                modelrms3.append(rmse3)
                modelrms4.append(rmse4)'''
                #4 models
                #total_pred = pred1*particle_loc[i][4]/self.max_value + \
                #    pred2*particle_loc[i][5]/self.max_value +\
                #    pred3*particle_loc[i][6]/self.max_value +\
                #    pred4*particle_loc[i][7]/self.max_value
                #model 2,3,4
                #total_pred = pred2*particle_loc[i][5]/self.max_value +\
                #        pred3*particle_loc[i][6]/self.max_value +\
                #        pred4*particle_loc[i][7]/self.max_value
                #model 1,3,4
                #total_pred = pred1*particle_loc[i][4]/self.max_value + \
                #    pred3*particle_loc[i][6]/self.max_value +\
                #    pred4*particle_loc[i][7]/self.max_value
                #model 1,2,3
                #total_pred = pred1*particle_loc[i][4]/self.max_value + \
                #    pred2*particle_loc[i][5]/self.max_value +\
                #    pred3*particle_loc[i][6]/self.max_value 
                #model 1,2,4
                #total_pred = pred1*particle_loc[i][4]/self.max_value + \
                #    pred2*particle_loc[i][5]/self.max_value +\
                #    pred4*particle_loc[i][7]/self.max_value
                #model 1,2
                #total_pred = pred1*particle_loc[i][4]/self.max_value + \
                #    pred2*particle_loc[i][5]/self.max_value 
                #model 1,3
                # total_pred = pred1*particle_loc[i][4]/self.max_value + \
                #     pred3*particle_loc[i][6]/self.max_value
                total_pred = pred1
                
                loss_re = mean_absolute_percentage_error(ytest, total_pred)
                del_pred1 = (pred1-ytest).tolist()
                #del_pred2 = (pred2-ytest).tolist()
                #del_pred3 = (pred3-ytest).tolist()
                #del_pred4 = (pred4-ytest).tolist()
                #4 models 
                #a = [del_pred1,del_pred1,del_pred1,del_pred2,del_pred2,del_pred3]
                #b = [del_pred2,del_pred3,del_pred4,del_pred3,del_pred4,del_pred4]
                #print(loss_re)
                
                #3 models: 1,2,3
                #a = [del_pred1,del_pred1,del_pred2]
                #b = [del_pred2,del_pred3,del_pred3]
                #3 models: 1,2,4
                #a = [del_pred1,del_pred1,del_pred2]
                #b = [del_pred2,del_pred4,del_pred4]
                #3 models: 2,3,4
                #a = [del_pred2,del_pred2,del_pred3]
                #b = [del_pred3,del_pred4,del_pred4]
                #3 models: 1,3,4
                #a = [del_pred1,del_pred1,del_pred3]
                #b = [del_pred3,del_pred4,del_pred4]
                #2 models
                a = [del_pred1]
                #b = [del_pred3]
                
                # a = list(itertools.chain.from_iterable(a))
                # b = list(itertools.chain.from_iterable(b))
                # #print(sp.stats.pearsonr(del_pred1, del_pred2))
                # #loss_corr = sp.stats.pearsonr(a, b)[1]*2/(len(trainY)**2-len(trainY))
                # loss_corr = sp.stats.pearsonr(a, b)[1]
                # #print(loss_corr)
                # modelrho.append(loss_corr)
                # print(loss_corr)
                # print(loss_re)
                # cv_scores.append(loss_re+loss_corr)
                cv_scores.append(loss_re)
                
            #cv_scores = model_selection.cross_val_score(model, trainX, trainY, cv=3,scoring='neg_root_mean_squared_error')
            fitness_value.append(np.mean(cv_scores))
        ### 2. 当前粒子群最优适应度函数值和对应的参数
        current_fitness = 1e9
        current_parameter = []
        for i in range(self.particle_num):
            if current_fitness > fitness_value[i]:
                current_fitness = fitness_value[i]
                current_parameter = particle_loc[i]

        return fitness_value, current_fitness, current_parameter

    ## 2.3  粒子位置更新
    def update(self, particle_loc, particle_dir, gbest_parameter, pbest_parameters):
        '''粒子群位置更新
        input:self(object):PSO类
              particle_loc(list):粒子群位置列表
              particle_dir(list):粒子群方向列表
              gbest_parameter(list):全局最优参数
              pbest_parameters(list):每个粒子的历史最优值
        output:particle_loc(list):新的粒子群位置列表
               particle_dir(list):新的粒子群方向列表
        '''
        ## 1.计算新的量子群方向和粒子群位置
        for i in range(self.particle_num):
            a1 = [x * self.w for x in particle_dir[i]]
            a2 = [y * self.c1 * random.random() for y in
                  list(np.array(pbest_parameters[i]) - np.array(particle_loc[i]))]
            #print(gbest_parameter)
            a3 = [z * self.c2 * random.random() for z in list(np.array(gbest_parameter) - np.array(particle_dir[i]))]
            
            
            particle_dir[i] = list(np.array(a1) + np.array(a2) + np.array(a3))
            #            particle_dir[i] = self.w * particle_dir[i] + self.c1 * random.random() * (pbest_parameters[i] - particle_loc[i]) + self.c2 * random.random() * (gbest_parameter - particle_dir[i])
            particle_loc[i] = list(np.array(particle_loc[i]) + np.array(particle_dir[i]))

        ## 2.将更新后的量子位置参数固定在[min_value,max_value]内 
        ### 2.1 每个参数的取值列表
        parameter_list = []
        for i in range(self.particle_dim):
            tmp1 = []
            for j in range(self.particle_num):
                tmp1.append(particle_loc[j][i])
            parameter_list.append(tmp1)
        ### 2.2 每个参数取值的最大值、最小值、平均值   
        value = []
        for i in range(self.particle_dim):
            tmp2 = []
            tmp2.append(max(parameter_list[i]))
            tmp2.append(min(parameter_list[i]))
            value.append(tmp2)

        for i in range(self.particle_num):
            for j in range(self.particle_dim):
                particle_loc[i][j] = (particle_loc[i][j] - value[j][1]) / (value[j][0] - value[j][1]) * (
                            self.max_value - self.min_value) + self.min_value


        return particle_loc, particle_dir

    ## 2.4 画出适应度函数值变化图
    def plot(self, results):
        '''画图
        '''
        X = []
        Y = []
        for i in range(self.iter_num):
            X.append(i + 1)
            Y.append(results[i])
        plt.plot(X, Y)
        plt.xlabel('Number of iteration', size=15)
        plt.ylabel('Value of CV', size=15)
        plt.title('PSO_RF parameter optimization')
        plt.show()

    ## 2.5 主函数
    def main(self):
        '''主函数
        '''
        results = []
        log = []
        best_fitness = 1e9
        ## 1、粒子群初始化
        particle_loc, particle_dir = self.swarm_origin()
        #print("HERE is the particle loc")
        #print(particle_loc)
        ## 2、初始化gbest_parameter、pbest_parameters、fitness_value列表
        ### 2.1 gbest_parameter
        gbest_parameter = []
        for i in range(self.particle_dim):
            gbest_parameter.append(0.0)
        ### 2.2 pbest_parameters
        pbest_parameters = []
        for i in range(self.particle_num):
            tmp1 = []
            for j in range(self.particle_dim):
                tmp1.append(0.0)
            pbest_parameters.append(tmp1)
        ### 2.3 fitness_value
        fitness_value = []
        for i in range(self.particle_num):
            fitness_value.append(best_fitness)
        #print(gbest_parameter)
        #print(pbest_parameters)

        ## 3.迭代
        for i in tqdm(range(self.iter_num)):
            ### 3.1 计算当前适应度函数值列表
            current_fitness_value, current_best_fitness, current_best_parameter = self.fitness(particle_loc)

            
            ### 3.2 求当前的gbest_parameter、pbest_parameters和best_fitness
            for j in range(self.particle_num):
                if current_fitness_value[j] < fitness_value[j]:
                    pbest_parameters[j] = particle_loc[j]
            if current_best_fitness < best_fitness:
                best_fitness = current_best_fitness
                gbest_parameter = current_best_parameter
            self.gbest_parameter = current_best_parameter #record the gbest_parameter
            print('iteration is :', i + 1, ';Best parameters:', gbest_parameter, ';Best fitness', best_fitness)
            results.append(best_fitness)
            self.gbest_value.append(best_fitness)
            ### 3.3 更新fitness_value
            fitness_value = current_fitness_value
            ### 3.4 更新粒子群
            particle_loc, particle_dir = self.update(particle_loc, particle_dir, gbest_parameter, pbest_parameters)
            ## 写入日志
            log.append((i, gbest_parameter[0], best_fitness))
            ##绘图

            # 绘制粒子适应度图
            os.makedirs('fig', exist_ok=True)
            plt.plot(list(range(0, len(current_fitness_value))), current_fitness_value)
            plt.title(i)
            plt.savefig(f"fig/{i}_适应度_{current_best_fitness}.png")
            # plt.show()
            # 绘制粒子位置
            # a = np.array(particle_loc)
            # x = a[:, 0].tolist()
            # y = a[:, 1].tolist()

            # plt.scatter(x, y)
            # plt.title(i)
            # plt.savefig(f"fig/{i}_粒子位置_{current_best_fitness}.png")
            # plt.show()

        ## 4.结果展示
        #results.sort()
        # self.plot(results)
        print(results)
        print('Final parameters are :', gbest_parameter)
        with open("log.pkl", "wb") as f:
            pickle.dump(log, f)

if __name__ == '__main__':
    print('----------------1.Load Data-------------------')
    trainX, trainY = load_data()
    print('----------------2.Parameter Seting------------')
    particle_num = 10
    particle_dim = 1
    iter_num = 100
    c1 = 2
    c2 = 2
    w = 9
    max_value = 500
    min_value = 10
    print('----------------3.PSO_RF-----------------')
    pso = PSO(particle_num, particle_dim, iter_num, c1, c2, w, max_value, min_value)
    pso.main()