import pandas as pd
import numpy as np
from scipy import signal
import os
import sys
sys.path.append('../')
from calculateSpreads import SpreadsFiringRate
from mesaureComplexity import getGeneralDataForDataFrame, complexityMeasurings 

class GetDataframeForClassification:
    def getInitialDataframe():
        data = {
            'name':'',
            'group': [],
            'matchGroup':[],
            'strong leg side':  [],
            'injured leg side': [],
            'muscle': [],
            'auswahl': [],
            'Mean FR8-13':[], 
            'Median FR8-13':[], 
            'SD FR8-13':[], 
            'Variance FR8-13':[], 
            'IQR FR8-13':[], 
            'Range FR8-13':[], 
            'ApEN default':[], 
            'SampEN default':[], 
            'ApEN r=0.05 m=2':[], 
            'SampEN r=0.05 m=2':[], 
            'Boxcounting': []
        }
        df = pd.DataFrame(data)
        return df
    
    def appenRowToDataFrame(df:pd.DataFrame, arrSpreads:list, arrComplexity:list, fileName:str):

        name = fileName.split('_')[0]
        muscle = fileName.split('_')[1] + '_' + fileName.split('_')[2]

        # spreads
        variance = SpreadsFiringRate.getVariance(arr=arrSpreads)
        #entropies
        r1 = np.nan
        r2 = 0.05
        m=2

        #boxcounting
        boxSlopes = complexityMeasurings.boxCountPoresPy(arrComplexity,len(arrComplexity),2000)

        data = {
            'name': name,
            'group': getGeneralDataForDataFrame.getGroupOfResearch(name),
            'matchGroup': getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['matchGroup'],
            'strong leg side':  getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['strong side'],
            'injured leg side': getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['injured side'],
            'muscle': getGeneralDataForDataFrame.getMuscleNumber(muscle),
            'auswahl': getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['auswahl'],
            'Mean FR8-13':SpreadsFiringRate.getArithmeticMean(arr=arrSpreads), 
            'Median FR8-13':SpreadsFiringRate.getMedian(arr=arrSpreads), 
            'SD FR8-13':SpreadsFiringRate.getStandardDeviation(variance=variance), 
            'Variance FR8-13':variance, 
            'IQR FR8-13':SpreadsFiringRate.getInterQuantileRange(arr=arrSpreads), 
            'Range FR8-13':SpreadsFiringRate.getRange(arr=arrSpreads), 
            'ApEN default':complexityMeasurings.approximateEntropyWithEntroPyHub(arrComplexity,m,r1)[0][2], 
            'SampEN default':complexityMeasurings.sampleEntropyWithEntroPyHub(arrComplexity,m,r1)[0][2], 
            'ApEN r=0.05 m=2':complexityMeasurings.approximateEntropyWithEntroPyHub(arrComplexity,m,r2)[0][2], 
            'SampEN r=0.05 m=2':complexityMeasurings.sampleEntropyWithEntroPyHub(arrComplexity,m,r2)[0][2], 
            'Boxcounting': np.mean(boxSlopes[4:8])
        }

        df = pd.concat([df, pd.DataFrame([data])], ignore_index=True)
        return df
    
    def getDataFrameForClassification(path:str, storingPath:str ='./', start:float=8.0, stop:float=13.0):
        df = GetDataframeForClassification.getInitialDataframe()
        # Files to open:
        # - NextEMGDataSpecs in DataCollection
        i = 0

        for file in os.listdir(path):
            if(i%10 == 0):
                print(df)
                print(file)
            #dataframe
            dfEMGSpecs = pd.read_csv(path+'/'+file,index_col='Unnamed: 0')

            #get channelwith highest snr
            #get data for channels
            emg = [dfEMGSpecs['Ch 5; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 6; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 7; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 8; VL(L) dEMG'].to_list()]
            # sampling rate EMG
            sre = 2000
            emgt = signal.detrend(emg)
            emgf = getGeneralDataForDataFrame.EMGfilt([emgt,sre])

            #get needed array to measure complexity
            arrtemp = getGeneralDataForDataFrame.getArrWithHighestSNR(emgf)
            timeList = (dfEMGSpecs['time'].astype(float)).to_list()
            #get array fpr correct time slot
            arrChannel = getGeneralDataForDataFrame.getArrayForTimeSlope(arrtemp,timeList,start,stop)

            # get array to calculate Spreads from FR8-13
            muscleSign = file.split('_')[1]
            if(file.split('_')[2]== 'lateralis'):
                muscleSign += 'VL'
            elif(file.split('_')[2] == 'medialis'):
                muscleSign += 'VM'
            else:
                print('ERROR')
                break

            name = file.split('_')[0]
            pathExcleFile = '../../DataCollection/mvcExcelData/'+name + '_' + muscleSign + '.csv'
            dfForSpreads = pd.read_csv(pathExcleFile)
            nanList = dfForSpreads[dfForSpreads['MU'].isna()]
            if(len(nanList)<1):
                endOfDtaframe = dfForSpreads.shape[0]
            else:
                endOfDtaframe = nanList.index[0]
            arrTemp = dfForSpreads['FR8-13'][0:endOfDtaframe]
            arrFiringRate = arrTemp.astype(float).tolist()
            #get all data for entry
            df = GetDataframeForClassification.appenRowToDataFrame(df=df,arrSpreads=arrFiringRate,arrComplexity=arrChannel,fileName=file)
            i+=1

        df.sort_values(by=['group','name'],ascending=True, inplace=True)
        df.to_csv(storingPath)
        return df