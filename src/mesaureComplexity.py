import pandas as pd
import numpy as np
import EntropyHub
import entropy as ent
from itertools import combinations
from scipy.signal import correlate
from scipy import signal
import os
from scipy.signal import butter,filtfilt
import sys
import porespy as ps
sys.path.append('../')
from calculateSpreads import SpreadsFiringRate

class getGeneralDataForDataFrame():
    #initial Dataframe
    def getInitialDataFrame():
        data = {
            'name':'',
            'group': [],
            'strong leg side':  [],
            'injured leg side': [],
            'muscle': [],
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
            #'box_countingV1':[], #histogramm
            #'box_countingV2':[], #hporespy package
            #'correlation with FFT': []
        }
        df = pd.DataFrame(data)
        return df
    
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
                'strong side': re
            },
            'ErHu96':{
                'injured side': '',
                'strong side': re
            },
            'ErRe96':{
                'injured side': '',
                'strong side': li
            },
            'FlKa87':{
                'injured side': '',
                'strong side': re
            },
            'FrEi95':{
                'injured side': '',
                'strong side': li
            },
            'FuYa93':{
                'injured side': '',
                'strong side': re
            },
            'JoAr92':{
                'injured side': '',
                'strong side': re
            },
            'MaAj93':{
                'injured side': '',
                'strong side': re
            },
            'PaKa95':{
                'injured side': '',
                'strong side':re
            },
            'ToSi89':{
                'injured side':'',
                'strong side': re
            },
            'ChBr85':{
                'injured side': li,
                'strong side':re
            },
            'FaHa93':{
                'injured side': re,
                'strong side': re
            },
            'LoRa98':{
                'injured side': re,
                'strong side': re
            },
            'MiNe96':{
                'injured side': re,
                'strong side': re
            },
            'NoMe81':{
                'injured side': li,
                'strong side': re
            },
            'PaGl93':{
                'injured side': re,
                'strong side': re
            },
            'SePa96':{
                'injured side': re,
                'strong side': re
            },
            'StMa82':{
                'injured side': re,
                'strong side': re
            },
            'ThWe83':{
                'injured side': li,
                'strong side': re
            },
            'ViLu99':{
                'injured side': li,
                'strong side': li
            },
            'AlLe96':{
                'injured side': re,
                'strong side': re
            },
            'AlSc92':{
                'injured side': li,
                'strong side': re
            },
            'AnAl99':{
                'injured side': li,
                'strong side': re
            },
            'ChHe81':{
                'injured side': re,
                'strong side': re
            },
            'ErHo97':{
                'injured side': re,
                'strong side': re
            },
            'FlSe93':{
                'injured side': re,
                'strong side': re
            },
            'JoKo96':{
                'injured side': li,
                'strong side': re
            },
            'JuJa99':{
                'injured side': li,
                'strong side': re
            },
            'SiHe84':{
                'injured side': re,
                'strong side': re
            },
            'StKe85':{
                'injured side': re,
                'strong side': re
            }
        }
        return dictOfPatient[key]

    #get Array with highest SNR and correct Timeslot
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
    
    #get data for one row
    def appendRowToDataframe(df:pd.DataFrame, fileName:str,arr:list, timeList:list,start:float=8.0, stop:float=13.0,m:int=2,r:float=np.nan):
        data = getGeneralDataForDataFrame.getDataForRow(arr, timeList,start,stop, fileName,m,r)
        df = pd.concat([df, pd.DataFrame([data])], ignore_index=True)
        return df
    
    def getDataForRow(arr:list,timeList:list,start:float,stop:float, fileName:str,m:int=2,r:float=np.nan):
        idxStart = timeList.index(start)
        idxEnd = timeList.index(stop)

        timeSlotArr = list(arr[idxStart:idxEnd+1])
        name = fileName.split('_')[0]
        muscle = fileName.split('_')[1] + '_' + fileName.split('_')[2]
        variance = SpreadsFiringRate.getVariance(timeSlotArr)
        
        data = {
            'name': name,
            'group': getGeneralDataForDataFrame.getGroupOfResearch(name),
            'strong leg side':  getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['strong side'],
            'injured leg side': getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['injured side'],
            'muscle': getGeneralDataForDataFrame.getMuscleNumber(muscle),
            'arithmetic mean':SpreadsFiringRate.getArithmeticMean(timeSlotArr),
            'median': SpreadsFiringRate.getMedian(timeSlotArr),
            'variance': variance,
            'standart deviation': SpreadsFiringRate.getStandardDeviation(variance),
            'range (max-min)': SpreadsFiringRate.getRange(timeSlotArr),
            'interquantile Range': SpreadsFiringRate.getInterQuantileRange(timeSlotArr),
            'apEN_V1':complexityMeasurings.approximateEntropyWithEntroPyHub(timeSlotArr,m,r)[0][2], #entropy_hub
            #'apEN_V2':complexityMeasurings.approximateEntropyWithEntroPy(timeSlotArr), #entropy
            #'apEN_V3':complexityMeasurings.approximateEntropy(timeSlotArr,m,r), #own implementation
            'sampEN_V1':complexityMeasurings.sampleEntropyWithEntroPyHub(timeSlotArr,m,r)[0][2], #entropy_hub
            #'sampEN_V2':complexityMeasurings.sampleEntropyWithEntroPy(timeSlotArr), #entropy
            #'sampEN_V3':complexityMeasurings.sampleEntropy(timeSlotArr,m,r), #own implementation
            #'box_countingV1':'', #histogramm -> Zuvor muss plot erstellt werden fragwürdig ob notwendig
            #'box_countingV2': '',#complexityMeasurings.boxCountPoresPy(timeSlotArr), #hporespy package
            #'correlation with FFT': complexityMeasurings.correlateFFT(timeSlotArr,timeSlotArr),
            #'timeslot:' + str(start) + '-' + str(stop): timeSlotArr 
        }
        return data

    def getDataFrameWithSpreadsOfRawData(path:str, storingPath:str ='./channelSpreadsWithoutABS.csv', start:float=8.0, stop:float=13.0,m:int=2,r:float=np.nan):
        df = getGeneralDataForDataFrame.getInitialDataFrame()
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
            df = getGeneralDataForDataFrame.appendRowToDataframe(df,file,arr,timeList, start, stop,m,r)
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
    
    #fast fourier transformation
    def correlateFFT(arr1:list,arr2:list,mode:str='full',method:str='fft'):
        return correlate(arr1,arr2,mode,method) #array like
    
    #boxcounting
    def boxCountPoresPy(arr:list):
        im = ps.generators.sierpinski_foam(4,5)
        data = ps.metrics.boxcount(im)

        return 
    
    