import pandas as pd
import numpy as np 
import math 
import os
from scipy.signal import butter,filtfilt
from scipy import signal
from scipy.io import loadmat as lm
from scipy.stats import linregress


class SpreadsFiringRate():
    def appendRowToDataframe(df:pd.DataFrame, fileName:str,arr:list):
        data = SpreadsFiringRate.getDataForRow(fileName,arr=arr)
        df = pd.concat([df, pd.DataFrame([data])], ignore_index=True)
        return df
    
    def getArithmeticMean(arr:list):
        if(len(arr)>1):
            meanOfList = sum(arr)/len(arr)
        elif(len(arr)==1):
            meanOfList = arr[0]
        else:
            meanOfList = np.nan
        return meanOfList
    
    def getMedian(arr:list):
        if(len(arr)>0):
            valueOfMiddle = arr[round(len(arr)/2)]
        else:
            valueOfMiddle = np.nan
        return valueOfMiddle
    
    def getRange(arr:list):
        maxVal = max(arr)
        minVal = min(arr)
        return abs(maxVal-minVal)
    
    def getStandardDeviation(variance:float):
        #Empirische Standardabweichung -> Wurzel der Varianz
        return math.sqrt(variance)
    
    def getInterQuantileRange(arr:list):
        #Interquartilsabstand (Deskriptive Statistik)
        #{\displaystyle IQR=Q_{0{,}75}-Q_{0{,}25}}
        thirdQuantile = np.quantile(arr,0.75)
        firstQuantile = np.quantile(arr,0.25)

        return thirdQuantile-firstQuantile
    
    def getVariance(arr:list):
        # empirische Varianz
        #{\displaystyle {\tilde {s}}_{x}^{2}={\frac {1}{n}}\sum \limits _{i=1}^{n}\left(x_{i}-{\overline {x}}\right)^{2}}
        sumOfVal = 0
        arithmeticMean = SpreadsFiringRate.getArithmeticMean(arr)
        for x_i in arr:
            squareOdDifference = math.pow((x_i-arithmeticMean),2)
            sumOfVal += squareOdDifference
        
        if(len(arr)>1):
            result = sumOfVal/(len(arr)-1)
        else:
            result = 0
        return result
    
    def getDataForRow(fileName:str,arr:list):
        nameOfPerson = fileName.split('_')[0]
        muscleNumber = SpreadsFiringRate.getMuscleNumber(fileName.split('_')[1].split('.')[0])
        groupeOfResearch = SpreadsFiringRate.getGroupOfResearch(nameOfPerson)
        arithmeticMean = SpreadsFiringRate.getArithmeticMean(arr)
        medianVal = SpreadsFiringRate.getMedian(arr)
        variance = SpreadsFiringRate.getVariance(arr)
        standartDeviation = SpreadsFiringRate.getStandardDeviation(variance)
        minMaxRange = SpreadsFiringRate.getRange(arr)
        interquantileRange = SpreadsFiringRate.getInterQuantileRange(arr)

        data = {
            'name': nameOfPerson,
            'group': groupeOfResearch,
            'muscle': muscleNumber,
            'strong leg side':  general.getInjurendANdStrongLegSide(nameOfPerson)['strong side'],
            'injured leg side': general.getInjurendANdStrongLegSide(nameOfPerson)['injured side'],
            'auswahl': general.getInjurendANdStrongLegSide(nameOfPerson)['auswahl'],
            'arithmetic mean':arithmeticMean,
            'median': medianVal,
            'variance': variance,
            'standart deviation': standartDeviation,
            'range (max-min)': minMaxRange,
            'interquantile Range': interquantileRange
        }

        return data
    
    def getMuscleNumber(s:str):
        if(s=='liVL'):
            return 1
        elif(s=='reVL'):
            return 3
        elif (s=='liVM'):
            return 2
        elif(s=='reVM'):
            return 4
        else:
            return np.nan
    
    def getGroupOfResearch(s:str):
        if(s in ['BeRe87','ErHu96','ErRe96','FlKa87','FrEi95','FuYa93','JoAr92','MaAj93','PaKa95','ToSi89']):
            return 1
        elif(s in ['ChBr85','FaHa93','LoRa98','MiNe96','NoMe81','PaGl93','SePa96','StMa82','ThWe83','ViLu99']):
            return 2
        elif(s in ['AlLe96','AlSc92','AnAl99','ChHe81','ErHo97','FlSe93','JoKo96','JuJa99','SiHe84','StKe85']):
            return 3
        else:
            return np.nan
        
    def getInitialDataFrame():
        data = {
            'name':'',
            'group': [],
            'muscle': [],
            'strong leg side':  [],
            'injured leg side': [],
            'auswahl': [],
            'arithmetic mean':[],
            'median': [],
            'variance': [],
            'standart deviation': [],
            'range (max-min)': [],
            'interquantile Range': []
        }
        df = pd.DataFrame(data)
        return df
    
    def getDataFrameForAllPeople(folder:str,colName:str):
        df = SpreadsFiringRate.getInitialDataFrame()
        for file in os.listdir(folder):
            dfTemp = pd.read_csv(folder+'/'+file)
            nanList = dfTemp[dfTemp['MU'].isna()]
            if(len(nanList)<1):
                stop = dfTemp.shape[0]
            else:
                stop = nanList.index[0]
            arr = dfTemp[colName][0:stop]
            arr = (arr.astype(float)).tolist()
            df = SpreadsFiringRate.appendRowToDataframe(df,file,arr)
        df.sort_values(by=['group','name'],ascending=True, inplace=True)
        df.to_csv('../../DataCollection/spreads/'+colName+'.csv')
        
        return df

class general():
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

class SpreadsRawData():
    def getArrWithHighestSNR(arr:list):
        maxSNR = 0
        arrWithHighestSNR=[]
        for i in range(len(arr)):
            snr =SpreadsRawData.calculateSNR(arr[i])
            print(snr)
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
    
    def getMuscleNumber(s1:str,s2:str):
        if(s1=='li' and s2 =='lateralis'):
            return 'liVL'
        elif(s1=='re' and s2 =='lateralis'):
            return 'reVL'
        elif (s1=='li' and s2 =='medialis'):
            return 'liVM'
        elif(s1=='re' and s2 =='medialis'):
            return 'reVM'
        else:
            return np.nan
        
    def getSpreadsForTimeSlot(arr:list,timeList:list,start:float,stop:float):
        idxStart = timeList.index(start)
        idxEnd = timeList.index(stop)

        arrExtract = list(arr[idxStart:idxEnd+1])
        variance = SpreadsFiringRate.getVariance(arrExtract)

        data = {
            'mean': SpreadsFiringRate.getArithmeticMean(arrExtract),
            'median':SpreadsFiringRate.getMedian(arrExtract),
            'IQR': SpreadsFiringRate.getInterQuantileRange(arrExtract),
            'Range (max-min)': SpreadsFiringRate.getRange(arrExtract),
            'SD': SpreadsFiringRate.getStandardDeviation(variance),
            'Variance': variance
        }

        return data
    
    def getSpreadsAndDataForRowInDataFrame(arr:list,file:str,timeList:list):
        name = file.split('.')[0].split('_')[0]
        groupName = SpreadsFiringRate.getGroupOfResearch(file.split('.')[0].split('_')[0])
        muscle = SpreadsRawData.getMuscleNumber(file.split('.')[0].split('_')[1],file.split('.')[0].split('_')[2])
        spreads_8_to_13 = SpreadsRawData.getSpreadsForTimeSlot(arr,timeList,8,13)
        spreads_8_to_23 = SpreadsRawData.getSpreadsForTimeSlot(arr,timeList,8,23)
        spreads_13_to_18 = SpreadsRawData.getSpreadsForTimeSlot(arr,timeList,13,18)

        data = {
            'name': name,
            'group':  groupName,
            'muscle': muscle,
            'Arithmetic mean 8-13': spreads_8_to_13['mean'],
            'median 8-13':spreads_8_to_13['median'],
            'IQR 8-13': spreads_8_to_13['IQR'],
            'Range (max-min) 8-13': spreads_8_to_13['Range (max-min)'],
            'SD 8-13': spreads_8_to_13['SD'],
            'Variance 8-13': spreads_8_to_13['Variance'],
            'Arithmetic mean 8-23': spreads_8_to_23['mean'],
            'median 8-23':spreads_8_to_23['median'],
            'IQR 8-23': spreads_8_to_23['IQR'],
            'Range (max-min) 8-23': spreads_8_to_23['Range (max-min)'],
            'SD 8-23': spreads_8_to_23['SD'],
            'Variance 8-23': spreads_8_to_23['Variance'],
            'Arithmetic mean 13-18': spreads_13_to_18['mean'],
            'median 13-18':spreads_13_to_18['median'],
            'IQR 13-18': spreads_13_to_18['IQR'],
            'Range (max-min) 13-18': spreads_13_to_18['Range (max-min)'],
            'SD 13-18': spreads_13_to_18['SD'],
            'Variance 13-18': spreads_13_to_18['Variance']
        }
        return data
    
    def getInitialDataFrame():
        data = {
            'name': [],
            'group':  [],
            'muscle': [],
            'Arithmetic mean 8-13': [],
            'median 8-13':[],
            'IQR 8-13': [],
            'Range (max-min) 8-13': [],
            'SD 8-13': [],
            'Variance 8-13': [],
            'Arithmetic mean 8-23': [],
            'median 8-23':[],
            'IQR 8-23': [],
            'Range (max-min) 8-23': [],
            'SD 8-23': [],
            'Variance 8-23': [],
            'Arithmetic mean 13-18': [],
            'median 13-18':[],
            'IQR 13-18': [],
            'Range (max-min) 13-18': [],
            'SD 13-18': [],
            'Variance 13-18': []
        }
        df = pd.DataFrame(data)
        return df
    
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
    
    def getDataFrameWithSpreadsOfRawData(path:str, storingPath:str ='./channelSpreadsWithoutABS.csv'):
        df = SpreadsRawData.getInitialDataFrame()

        for file in os.listdir(path):
            #dataframe
            dfEMGSpecs = pd.read_csv(path+'/'+file,index_col='Unnamed: 0')
            #get data for channels
            emg = [dfEMGSpecs['Ch 5; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 6; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 7; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 8; VL(L) dEMG'].to_list()]
            # sampling rate EMG
            sre = 2000
            emgt = signal.detrend(emg)
            emgf = SpreadsRawData.EMGfilt([emgt,sre])
            timeList = (dfEMGSpecs['time'].astype(float)).to_list()
            #get importanst array
            arr = SpreadsRawData.getArrWithHighestSNR(emgf)
            data = SpreadsRawData.getSpreadsAndDataForRowInDataFrame(arr,file,timeList)
            df = pd.concat([df, pd.DataFrame([data])], ignore_index=True)

        df.to_csv(storingPath)
        return storingPath
    
class SlopesRecruitmentToAvgFR():
    def getDataForRow(file:str,x:list,y:list):
        name = file.split('_')[0]
        groupName = SpreadsFiringRate.getGroupOfResearch(name)
        muscle = file.split('_')[1].split('.')[0]
        b, a, r, p, std = linregress(x,y)
        
        data = {
            'name': name,
            'group':  groupName,
            'muscle': muscle,
            'b':b,
            'a':a,
            'r':r,
            'p':p,
            'std':std
        }
        return data
    
    def getDataFrameWithSpreadsOfRawData(path:str, storingPath:str ='./slopesRecruitement2AvgFr.csv'):
        data = {
            'name': [],
            'group':  [],
            'muscle': [],
            'b':[],
            'a':[],
            'r':[],
            'p':[],
            'std':[]
        }
        df = pd.DataFrame(data)

        for file in os.listdir(path):
            #dataframe
            dfTemp = pd.read_csv(path+'/'+file,index_col='Unnamed: 0')
            nanList = dfTemp[dfTemp['MU'].isna()]
            if(len(nanList)<1):
                stop = dfTemp.shape[0]
            else:
                stop = nanList.index[0]
            #get importanst array
            x =dfTemp['RT'][:stop].astype(float)
            y = dfTemp['avgFR'][:stop].astype(float)
            data = SlopesRecruitmentToAvgFR.getDataForRow(file,x,y)
            df = pd.concat([df, pd.DataFrame([data])], ignore_index=True)

        df.to_csv(storingPath)
        return df
    
class meanOfSelectesRows():
    def getMean(path:str, storingPath: str, colName: str):
        emptyData = {
            'name': [],
            'group': [],
            'mean '+colName:[]
        }
        df = pd.DataFrame(emptyData)

        #read all files
        for file in os.listdir(path):
            dfTemp = pd.read_csv(path+'/'+file)
            name = file.split('_')[0]
            nanList = dfTemp[dfTemp[colName].isna()]
            if len(nanList)  > 0:
                arr = dfTemp[colName][:nanList.index[0]].astype(float)
            else:
                arr = dfTemp[colName][:].astype(float)
            data = {
                'name': name,
                'group': SpreadsFiringRate.getGroupOfResearch(name),
                'muscle': SpreadsFiringRate.getMuscleNumber(file.split('_')[1].split('.')[0]),
                'mean ' + colName: np.mean(arr.astype(float))
            }
            df = pd.concat([df, pd.DataFrame([data])], ignore_index=True)

        df.to_csv(storingPath)
        return df
    def getSD(path:str, storingPath: str, colName: str):
        emptyData = {
            'name': [],
            'group': [],
            'SD '+colName:[]
        }
        df = pd.DataFrame(emptyData)

        #read all files
        for file in os.listdir(path):
            dfTemp = pd.read_csv(path+'/'+file)
            name = file.split('_')[0]
            nanList = dfTemp[dfTemp[colName].isna()]
            if len(nanList)  > 0:
                arr = dfTemp[colName][:nanList.index[0]].astype(float)
            else:
                arr = dfTemp[colName][:].astype(float)

            data = {
                'name': name,
                'group': SpreadsFiringRate.getGroupOfResearch(name),
                'muscle': SpreadsFiringRate.getMuscleNumber(file.split('_')[1].split('.')[0]),
                'SD ' + colName: np.sqrt(SpreadsFiringRate.getVariance(arr))
            }
            df = pd.concat([df, pd.DataFrame([data])], ignore_index=True)

        df.to_csv(storingPath)
        return df