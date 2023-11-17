import pandas as pd
import numpy as np
import EntropyHub
import entropy as ent
from itertools import combinations
from scipy import signal
import os
from scipy.signal import butter,filtfilt
import sys
import porespy as ps
from sklearn import preprocessing

sys.path.append('../')
from calculateSpreads import SpreadsFiringRate

class getGeneralDataForDataFrame():
    # mucsle
    def getMuscleNumber(s:str):
        if(s=='li_lateralis'):
            return 1
        elif(s=='re_lateralis'):
            return 3
        elif (s=='li_medialis'):
            return 2
        elif(s=='re_medialis'):
            return 4
        else:
            return np.nan
    
    #group
    def getGroupOfResearch(s:str):
        if(s in ['BeRe87','ErHu96','ErRe96','FlKa87','FrEi95','FuYa93','JoAr92','MaAj93','PaKa95','ToSi89']):
            return 1
        elif(s in ['ChBr85','FaHa93','LoRa98','MiNe96','NoMe81','PaGl93','SePa96','StMa82','ThWe83','ViLu99']):
            return 2
        elif(s in ['AlLe96','AlSc92','AnAl99','ChHe81','ErHo97','FlSe93','JoKo96','JuJa99','SiHe84','StKe85']):
            return 3
        else:
            return np.nan

    #strong leg and injured leg
    def getInjurendANdStrongLegSide(key:str):
        li = 'links'
        re = 'rechts'
        dictOfPatient ={
            'BeRe87':{
                'injured side': '',
                'strong side': re,
                'matchGroup': '3',
                'auswahl': li
            },
            'ErHu96':{
                'injured side': '',
                'strong side': re,
                'matchGroup': '5',
                'auswahl':  re
            },
            'ErRe96':{
                'injured side': '',
                'strong side': li,
                'matchGroup': '8',
                'auswahl': li
            },
            'FlKa87':{
                'injured side': '',
                'strong side': re,
                'matchGroup': '10',
                'auswahl': li
            },
            'FrEi95':{
                'injured side': '',
                'strong side': li,
                'matchGroup': '1',
                'auswahl': li
            },
            'FuYa93':{
                'injured side': '',
                'strong side': re,
                'matchGroup': '4',
                'auswahl': li
            },
            'JoAr92':{
                'injured side': '',
                'strong side': re,
                'matchGroup': '2',
                'auswahl': re
            },
            'MaAj93':{
                'injured side': '',
                'strong side': re,
                'matchGroup': '6',
                'auswahl': li
            },
            'PaKa95':{
                'injured side': '',
                'strong side':re,
                'matchGroup': '7',
                'auswahl': li
            },
            'ToSi89':{
                'injured side':'',
                'strong side': re,
                'matchGroup': '9',
                'auswahl': li
            },
            'ChBr85':{
                'injured side': li,
                'strong side':re,
                'matchGroup': '10',
                'auswahl': ''
            },
            'FaHa93':{
                'injured side': re,
                'strong side': re,
                'matchGroup': '6',
                'auswahl': ''
            },
            'LoRa98':{
                'injured side': re,
                'strong side': re,
                'matchGroup': '5',
                'auswahl': ''
            },
            'MiNe96':{
                'injured side': re,
                'strong side': re,
                'matchGroup': '8',
                'auswahl': ''
            },
            'NoMe81':{
                'injured side': li,
                'strong side': re,
                'matchGroup': '2',
                'auswahl': ''
            },
            'PaGl93':{
                'injured side': re,
                'strong side': re,
                'matchGroup': '4',
                'auswahl': ''
            },
            'SePa96':{
                'injured side': re,
                'strong side': re,
                'matchGroup': '7',
                'auswahl': ''
            },
            'StMa82':{
                'injured side': re,
                'strong side': re,
                'matchGroup': '3',
                'auswahl': ''
            },
            'ThWe83':{
                'injured side': li,
                'strong side': re,
                'matchGroup': '9',
                'auswahl': ''
            },
            'ViLu99':{
                'injured side': li,
                'strong side': li,
                'matchGroup': '1',
                'auswahl': ''
            },
            'AlLe96':{
                'injured side': re,
                'strong side': re,
                'matchGroup': '5',
                'auswahl': ''
            },
            'AlSc92':{
                'injured side': li,
                'strong side': re,
                'matchGroup': '7',
                'auswahl': ''
            },
            'AnAl99':{
                'injured side': li,
                'strong side': re,
                'matchGroup': '8',
                'auswahl': ''
            },
            'ChHe81':{
                'injured side': re,
                'strong side': re,
                'matchGroup': '2',
                'auswahl': ''
            },
            'ErHo97':{
                'injured side': re,
                'strong side': re,
                'matchGroup': '10',
                'auswahl': ''
            },
            'FlSe93':{
                'injured side': re,
                'strong side': re,
                'matchGroup': '6',
                'auswahl': ''
            },
            'JoKo96':{
                'injured side': li,
                'strong side': re,
                'matchGroup': '1',
                'auswahl': ''
            },
            'JuJa99':{
                'injured side': li,
                'strong side': re,
                'matchGroup': '4',
                'auswahl': ''
            },
            'SiHe84':{
                'injured side': re,
                'strong side': re,
                'matchGroup': '9',
                'auswahl': ''
            },
            'StKe85':{
                'injured side': re,
                'strong side': re,
                'matchGroup': '3',
                'auswahl': ''
            }
        }
        return dictOfPatient[key]

    #get Array with highest SNR
    def getArrWithHighestSNR(arr:list):
        maxSNR = 0
        arrWithHighestSNR=[]
        for i in range(len(arr)):
            snr =getGeneralDataForDataFrame.calculateSNR(arr[i])
            if(snr > maxSNR):
                maxSNR = snr
                arrWithHighestSNR = arr[i]
        return arrWithHighestSNR
    
    def calculateSNR(arr:list):
        bgsig = arr[0:4000] #background signal
        bgAmp = np.mean(abs(bgsig))
        snr1 = abs(arr[12000:32000]) #first ten seconds
        sigAmp = np.mean(snr1)
        snr2 = round(20*np.log10(sigAmp/bgAmp),1)
        return snr2
    
    def EMGfilt(emg):
        if len(emg) < 1 or len(emg) > 2:
            raise ValueError("Invalid number of arguments")
        
        x = emg[0]
        if len(emg) == 1:
            fs = 2000
        else:
            fs = emg[1]
        
        #BUTTERWORTH filters high-pass and low-pass
        HPorder = 2        # Order of the high-pass filter
        LPorder = 8        # Order of the low-pass filter
        HPcut = 20         # Cut-frequency of the high-pass filter
        LPcut = 400        # Cut-frequency of the low-pass filter
        
        B1, A1 = butter(HPorder, HPcut/(fs/2), 'high')
        B2, A2 = butter(LPorder, LPcut/(fs/2))
        
        #BUTTERWORTH filters stop-band
        b_50, a_50 = butter(1, [49/(fs/2), 51/(fs/2)], 'stop')
        b_100, a_100 = butter(1, [99/(fs/2), 101/(fs/2)], 'stop')
        b_150, a_150 = butter(1, [149/(fs/2), 151/(fs/2)], 'stop')
        b_200, a_200 = butter(1, [199/(fs/2), 201/(fs/2)], 'stop')
        b_250, a_250 = butter(1, [249/(fs/2), 251/(fs/2)], 'stop')
        b_300, a_300 = butter(1, [299/(fs/2), 301/(fs/2)], 'stop')
        b_350, a_350 = butter(1, [349/(fs/2), 351/(fs/2)], 'stop')

        #RESULTING Filter
        b = np.convolve(np.convolve(np.convolve(np.convolve(np.convolve(np.convolve(np.convolve(np.convolve(b_50, b_100), b_150), b_200), b_250), b_300), b_350), B1), B2)
        a = np.convolve(np.convolve(np.convolve(np.convolve(np.convolve(np.convolve(np.convolve(np.convolve(a_50, a_100), a_150), a_200), a_250), a_300), a_350), A1), A2)
        
        #BIDIRECTIONAL (zero phase) filtering
        emg = filtfilt(b, a, x) 
        
        return emg
       
    #get correct timeslot
    def getArrayForTimeSlope(arr1:list,timeArr:list,start:float=8.0,stop:float=13.0):
        idxStart = timeArr.index(start)
        idxEnd = timeArr.index(stop)

        timeSlotArr = list(arr1[idxStart:idxEnd+1])

        return timeSlotArr

class getEntropy():
     #initial Dataframe
    def getInitialDataFrameForEntropy():
        data = {
            'name':'',
            'group': [],
            'matchGroup': [],
            'strong leg side':  [],
            'injured leg side': [],
            'muscle': [],
            'auswahl':[],
            'arithmetic mean':[],
            'median': [],
            'variance': [],
            'standart deviation': [],
            'range (max-min)': [],
            'interquantile Range': [],
            'apEN_V1':[], #entropy_hub
            #'apEN_V2':[], #entropy
            #'apEN_V3':[], #own implementation
            'sampEN_V1':[], #entropy_hub
            #'sampEN_V2':[], #entropy
            #'sampEN_V3':[], #own implementation
        }
        df = pd.DataFrame(data)
        return df
    
    #get data for one row
    def appendRowToDataframeEntropy(df:pd.DataFrame, fileName:str,arr:list, timeList:list,start:float=8.0, stop:float=13.0,m:int=2,r:float=np.nan):
        timsSlotArr = getGeneralDataForDataFrame.getArrayForTimeSlope(arr,timeList,start,stop)
        data = getEntropy.getDataForRowForEntropy(timsSlotArr,fileName,m,r)
        df = pd.concat([df, pd.DataFrame([data])], ignore_index=True)
        return df

    def getDataForRowForEntropy(arr:list,fileName:str,m:int=2,r:float=np.nan):
        name = fileName.split('_')[0]
        muscle = fileName.split('_')[1] + '_' + fileName.split('_')[2]
        variance = SpreadsFiringRate.getVariance(arr)
        
        data = {
            'name': name,
            'group': getGeneralDataForDataFrame.getGroupOfResearch(name),
            'matchGroup': getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['matchGroup'],
            'strong leg side':  getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['strong side'],
            'injured leg side': getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['injured side'],
            'muscle': getGeneralDataForDataFrame.getMuscleNumber(muscle),
            'auswahl': getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['auswahl'],
            'arithmetic mean':SpreadsFiringRate.getArithmeticMean(arr),
            'median': SpreadsFiringRate.getMedian(arr),
            'variance': variance,
            'standart deviation': SpreadsFiringRate.getStandardDeviation(variance),
            'range (max-min)': SpreadsFiringRate.getRange(arr),
            'interquantile Range': SpreadsFiringRate.getInterQuantileRange(arr),
            'apEN_V1':complexityMeasurings.approximateEntropyWithEntroPyHub(arr,m,r)[0][2], #entropy_hub
            #'apEN_V2':complexityMeasurings.approximateEntropyWithEntroPy(arr), #entropy
            #'apEN_V3':complexityMeasurings.approximateEntropy(arr,m,r), #own implementation
            'sampEN_V1':complexityMeasurings.sampleEntropyWithEntroPyHub(arr,m,r)[0][2], #entropy_hub
            #'sampEN_V2':complexityMeasurings.sampleEntropyWithEntroPy(arr), #entropy
            #'sampEN_V3':complexityMeasurings.sampleEntropy(arr,m,r), #own implementation
        }
        return data
    
    def getDataFrameWithSpreadsOfRawDataEntropy(path:str, storingPath:str ='./channelSpreadsWithoutABS.csv', start:float=8.0, stop:float=13.0,m:int=2,r:float=np.nan):
        df = getEntropy.getInitialDataFrameForEntropy()
        # Files to open:
        # - NextEMGDataSpecs in DataCollection
        i = 0
        for file in os.listdir(path):
            if(i%10 == 0):
                print(df)
                print(file)
            #dataframe
            dfEMGSpecs = pd.read_csv(path+'/'+file,index_col='Unnamed: 0')
            #get data for channels
            emg = [dfEMGSpecs['Ch 5; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 6; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 7; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 8; VL(L) dEMG'].to_list()]
            # sampling rate EMG
            sre = 2000
            emgt = signal.detrend(emg)
            emgf = getGeneralDataForDataFrame.EMGfilt([emgt,sre])
            #get needed array
            arr = getGeneralDataForDataFrame.getArrWithHighestSNR(emgf)
            timeList = (dfEMGSpecs['time'].astype(float)).to_list()
            #get all data for entry
            df = getEntropy.appendRowToDataframeEntropy(df,file,arr,timeList, start, stop,m,r)
            i+=1
        df.sort_values(by=['group','name'],ascending=True, inplace=True)
        df.to_csv(storingPath)
        return df


class getBoxcountSlopes():
 
    def getInitialDataFrameForBoxCounting():
        data = {
            'name':'',
            'group': [],
            'matchGroup':[],
            'strong leg side':  [],
            'injured leg side': [],
            'muscle': [],
            'auswahl': [],
            'slope 1':[], 
            'slope 2':[], 
            'slope 3':[], 
            'slope 4':[], 
            'slope 5':[], 
            'slope 6':[], 
            'slope 7':[], 
            'slope 8':[], 
            'slope 9':[], 
            'slope 10':[], 
            'mean slope middle': []
        }
        df = pd.DataFrame(data)
        return df
    
    def appenRowToDataFrameForBoxcount(df:pd.DataFrame, arr:list, fileName:str, xSize:int, ySize:int):

        name = fileName.split('_')[0]
        muscle = fileName.split('_')[1] + '_' + fileName.split('_')[2]
        boxSlopes = complexityMeasurings.boxCountPoresPy(arr,xSize,ySize)

        data = {
            'name': name,
            'group': getGeneralDataForDataFrame.getGroupOfResearch(name),
            'matchGroup': getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['matchGroup'],
            'strong leg side':  getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['strong side'],
            'injured leg side': getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['injured side'],
            'muscle': getGeneralDataForDataFrame.getMuscleNumber(muscle),
            'auswahl': getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['auswahl'],
            'slope 1': boxSlopes[0], 
            'slope 2': boxSlopes[1], 
            'slope 3': boxSlopes[2], 
            'slope 4': boxSlopes[3], 
            'slope 5': boxSlopes[4], 
            'slope 6': boxSlopes[5], 
            'slope 7': boxSlopes[6], 
            'slope 8': boxSlopes[7], 
            'slope 9': boxSlopes[8], 
            'slope 10': boxSlopes[9], 
            'mean slope middle': np.mean(boxSlopes[4:8])
        }

        df = pd.concat([df, pd.DataFrame([data])], ignore_index=True)
        return df
    
    def getDataFrameForBoxcounting(path:str, storingPath:str ='./', start:float=8.0, stop:float=13.0,arraysize:int =2000):
        df = getBoxcountSlopes.getInitialDataFrameForBoxCounting()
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

            #get needed array
            arrtemp = getGeneralDataForDataFrame.getArrWithHighestSNR(emgf)
            timeList = (dfEMGSpecs['time'].astype(float)).to_list()
            #get array fpr correct time slot
            arr = getGeneralDataForDataFrame.getArrayForTimeSlope(arrtemp,timeList,start,stop)

            #get all data for entry
            df = getBoxcountSlopes.appenRowToDataFrameForBoxcount(df,arr,file,len(arr),arraysize)
            i+=1

        df.sort_values(by=['group','name'],ascending=True, inplace=True)
        df.to_csv(storingPath)
        return df
    
class getOtherFractaleDimensions():
    def getInitialDataFrameForFD():
        data = {
            'name':'',
            'group': [],
            'matchGroup':[],
            'strong leg side':  [],
            'injured leg side': [],
            'muscle': [],
            'auswahl': [],
            'katz': [],
            'higushi':[],
            'detrended fluctuation': []
        }
        df = pd.DataFrame(data)
        return df
    
    def appenRowToDataFrameForFD(df:pd.DataFrame, arr:list, fileName:str):

        name = fileName.split('_')[0]
        muscle = fileName.split('_')[1] + '_' + fileName.split('_')[2]

        data = {
            'name': name,
            'group': getGeneralDataForDataFrame.getGroupOfResearch(name),
            'matchGroup': getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['matchGroup'],
            'strong leg side':  getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['strong side'],
            'injured leg side': getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['injured side'],
            'muscle': getGeneralDataForDataFrame.getMuscleNumber(muscle),
            'auswahl': getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['auswahl'],
            'katz': complexityMeasurings.katzFractaledDimension(arr=arr),
            'higushi': complexityMeasurings.higushiFractaleDimension(arr=arr),
            'detrended fluctuation': complexityMeasurings.detrendedFluctuationAnalysis(arr=arr)
        }

        df = pd.concat([df, pd.DataFrame([data])], ignore_index=True)
        return df
    
    def getDataFrameForFD(path:str, storingPath:str ='./', start:float=8.0, stop:float=13.0):
        df = getOtherFractaleDimensions.getInitialDataFrameForFD()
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

            #get needed array
            arrtemp = getGeneralDataForDataFrame.getArrWithHighestSNR(emgf)
            timeList = (dfEMGSpecs['time'].astype(float)).to_list()
            #get array fpr correct time slot
            arr = getGeneralDataForDataFrame.getArrayForTimeSlope(arrtemp,timeList,start,stop)

            #get all data for entry
            df = getOtherFractaleDimensions.appenRowToDataFrameForFD(df,arr,file)
            i+=1

        df.sort_values(by=['group','name'],ascending=True, inplace=True)
        df.to_csv(storingPath)
        return df

class complexityMeasurings():
    #calculate Entropy with EntroPy package
    def approximateEntropyWithEntroPy(arr:list):
        apEn = ent.app_entropy(arr)
        return apEn

    def sampleEntropyWithEntroPy(arr:list):
        sEN = ent.sample_entropy(arr)
        return sEN

    # calculate EntroPy with EntropyHub package
    def approximateEntropyWithEntroPyHub(arr:list,m:int =2,r:float= np.nan):
        if np.isnan(r):
            r = 0.2 * np.std(arr)
        apEn = EntropyHub.ApEn(arr,m=m,r=r)
        return apEn

    def sampleEntropyWithEntroPyHub(arr:list,m:int =2,r:float= np.nan):
        if np.isnan(r):
            r = 0.2 * np.std(arr)
        sEN = EntropyHub.SampEn(arr,m=m,r=r)
        return sEN

    #approximate Entropy
    def approximateEntropy(arr:list,m:int,r:int):
        N = len(arr)
        apEN = abs(complexityMeasurings.__phiApEN(arr,m ,N,r) - complexityMeasurings.__phiApEN(arr,m+1,N,r))
        
        return apEN
    
    def __phiApEN(arr,m, N,r):
        x = []
        for i in range(N - m + 1):
            x.append(arr[i:i+m])
        C = []
        for x_i in x:
            numberOfj = 0
            for x_j in x:
                d_max = max(abs(x_i[k] -x_j[k]) for k in range(m))
                if d_max <= r:
                    numberOfj +=1
            C.append(numberOfj/(N-m+1))

        return (N - m + 1.0) ** (-1) * sum(np.log(C))
    
    #sample Entropy
    def sampleEntropy(arr:list,m:float,r:float):
        N = len(arr)
        a=complexityMeasurings.__phiSampEn(arr,m+1,N,r)
        b = complexityMeasurings.__phiSampEn(arr,m,N,r)
        sampEn = - np.log(a/b)
        return sampEn
    
    def __phiSampEn(arr,m,N,r):
        x=[]
        for i in range(N-m+1):
            x.append(arr[i:i+m])        
        return complexityMeasurings.get_matches(x,r)

    def get_matches(x:list, r:float):
        return len(list(filter(lambda x: complexityMeasurings.is_match(x[0], x[1], r), combinations(x, 2))))        
    
    def is_match(x_i:list, x_y:list, r:float):
        return all([abs(x - y) < r for (x, y) in zip(x_i, x_y)])
    
    #boxcounting
    def boxCountPoresPy(arr:list,xSize:int, ySize:int):
        graph_matrix = np.zeros((ySize+1, xSize))  # initialisize matrix

        x = complexityMeasurings.scalingData(arr, ySize)
        for i in range(xSize):
            x_val = np.floor(x[i]).astype(int)
            graph_matrix[x_val,i] = 1  
        data = ps.metrics.boxcount(graph_matrix)
        return data.slope
    
    def scalingData(arr:list, arrSize:int):
        liste = np.array([arr]).reshape(-1,1)
        scaler = preprocessing.MinMaxScaler(feature_range=(0,arrSize))
        normalizedlist=scaler.fit_transform(liste)
        normalizedlist.flatten()

        return normalizedlist
    
    def katzFractaledDimension(arr:list):
        fd = ent.katz_fd(arr)
        return fd

    def detrendedFluctuationAnalysis(arr:list):
        dfa = ent.detrended_fluctuation(arr)
        return dfa
    
    def higushiFractaleDimension(arr:list):
        hfd = ent.higuchi_fd(arr)
        return hfd