import pandas as pd
import numpy as np
from scipy import signal
from scipy.signal import butter,filtfilt
from scipy.signal import correlate
import plotly.graph_objects as go
import os
import sys
sys.path.append('../')

class CorrelateChannelData():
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
    
    def calculateSNR(arr:list):
        bgsig = arr[0:4000] #background signal
        bgAmp = np.mean(abs(bgsig))
        snr1 = abs(arr[12000:32000]) #first ten seconds
        sigAmp = np.mean(snr1)
        snr2 = round(20*np.log10(sigAmp/bgAmp),1)
        return snr2

    #get Array with highest SNR
    def getArrWithHighestSNR(arr:list):
        maxSNR = 0
        arrWithHighestSNR=[]
        for i in range(len(arr)):
            snr =CorrelateChannelData.calculateSNR(arr[i])
            if(snr > maxSNR):
                maxSNR = snr
                arrWithHighestSNR = arr[i]
        return arrWithHighestSNR

    #get correct timeslot
    def getArrayForTimeSlope(arr1:list,timeArr:list,start:float=8.0,stop:float=13.0):
        idxStart = timeArr.index(start)
        idxEnd = timeArr.index(stop)

        timeSlotArr = list(arr1[idxStart:idxEnd+1])

        return timeSlotArr
    
    #group
    def getGroup(s:str):
        if(s in ['BeRe87','ErHu96','ErRe96','FlKa87','FrEi95','FuYa93','JoAr92','MaAj93','PaKa95','ToSi89']):
            return '1'
        elif(s in ['ChBr85','FaHa93','LoRa98','MiNe96','NoMe81','PaGl93','SePa96','StMa82','ThWe83','ViLu99']):
            return '2'
        elif(s in ['AlLe96','AlSc92','AnAl99','ChHe81','ErHo97','FlSe93','JoKo96','JuJa99','SiHe84','StKe85']):
            return '3'
        else:
            return '0'
    
    # mucsle
    def getMuscleNumber(s:str):
        if(s=='li_lateralis'):
            return 1
        elif(s=='re_lateralis'):
            return 2
        elif (s=='li_medialis'):
            return 3
        elif(s=='re_medialis'):
            return 4
        else:
            return np.nan
    
    #strong leg and injured leg
    def getInjurendANdStrongLegSide(key:str, muscleName:str):
        li = 1
        re = 2
        if muscleName == 'medialis':
            li +=2
            re +=2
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
    
    #create plots
    def getFigure(text:str):
        fig = go.Figure()
        fig.update_layout(
                font_size=12,
                title={'text': 'Auto-Korrelation der Kanaldaten in der Zeit 8-13 im ' + text,
                        'x':0.5,'y':0.97, 'xanchor':'center','yanchor':'top',
                        'font':dict(size=25)},
                showlegend=True, width = 1400, height = 800,
                template='ggplot2')
        fig.update_xaxes(title='Index')
        fig.update_yaxes(title ='channel [V]')
        
        return fig

    def getAllInitialFigures():
        fig1 = CorrelateChannelData.getFigure('M. lateralis der unverletzten Seite')
        fig2 = CorrelateChannelData.getFigure('M. lateralis der verletzten Seite')
        fig3 = CorrelateChannelData.getFigure('M. medialis der unverletzten Seite')
        fig4 = CorrelateChannelData.getFigure('M. medialis der verletzten Seite')

        return fig1,fig2,fig3,fig4
    
    def addTraceToFigureAndGenerateOwnPlots(fig1: go.Figure, channel_cor:list,groupKey:str,newGroup:bool, muscleName:str, legSideText:str, nameOfPerson:str):
        groups = {
            '1': 'Kontrollgruppe',
            '2': 'Prima ACL',
            '3': 'Second ACL',
            '0': ''
        }
        colors = {
            '1': 'darkolivegreen',
            '2': 'dodgerblue',
            '3': 'firebrick',
            '0': None
        }
        indexList = np.arange(start=0,stop=len(channel_cor),step=1)
        if legSideText != 'schwachen' :
            fig1.add_trace(go.Scatter(x= indexList, y= channel_cor, mode='lines', name=groups[groupKey],legendgroup=groups[groupKey], showlegend=newGroup,marker = dict(color = colors[groupKey])))

        #save own plot
        title = muscleName + ' der ' + legSideText + ' Seite von '+ nameOfPerson
        fig2 = CorrelateChannelData.getFigure(title)
        musc = muscleName.split(' ')[1]
        fig2.add_trace(go.Scatter(x= indexList, y= channel_cor, mode='lines', name=groups[groupKey], showlegend=True,marker = dict(color = colors[groupKey])))
        fig2.write_html('../../DataCollection/Plots/correlation/autocorrelation_8-13_'+ musc + '_' +legSideText+ 'Seite_'+ nameOfPerson + '.html')
        fig2.write_image('../../DataCollection/Plots/correlation/autocorrelation_8-13_'+ musc + '_' +legSideText+ 'Seite_'+ nameOfPerson +'.png')
        
        return fig1
    
    #corrolate channel data
    def autocorrelationChannelData(arr:list,mode1:str = 'full',mode2:str = 'same',method:str = 'auto'):
        arr_cor = correlate(arr,arr,mode1,method)/CorrelateChannelData.NormCorrelate(arr,arr,mode2)
        return arr_cor

    def NormCorrelate(arr1:list, arr2:list,mode):
        dataLen = len(arr1)
        result = np.sqrt(correlate(arr1, arr2, mode=mode)[int(dataLen/2)] * correlate(arr1, arr2, mode=mode)[int(dataLen/2)])
        return result
    
    #all in one
    def getAllCorrelationPlots(path:str,storingPath:str,mode1:str='full',mode2:str='same',method:str='auto',start:float =8.0,stop:float=13.0):
        fig1,fig2,fig3,fig4 = CorrelateChannelData.getAllInitialFigures()
        groupsArr1 = []
        groupsArr2 = []
        groupsArr3 = []
        groupsArr4 = []

        for file in os.listdir(path):
            #dataframe
            dfEMGSpecs = pd.read_csv(path+'/'+file,index_col='Unnamed: 0')
            #get channel with highest snr in correct tomeslot
            emg = [dfEMGSpecs['Ch 5; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 6; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 7; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 8; VL(L) dEMG'].to_list()]
            # sampling rate EMG
            sre = 2000
            emgt = signal.detrend(emg)
            emgf = CorrelateChannelData.EMGfilt([emgt,sre])
            #get needed array
            arrTemp = CorrelateChannelData.getArrWithHighestSNR(emgf)
            timeList = (dfEMGSpecs['time'].astype(float)).to_list()
            #get array fpr correct time slot
            arr = CorrelateChannelData.getArrayForTimeSlope(arrTemp,timeList,start,stop)

            #correlation
            arr_cor = CorrelateChannelData.autocorrelationChannelData(arr,mode1,mode2,method)

            #add trace to correct figure
            name = file.split('_')[0]
            groupKey = CorrelateChannelData.getGroup(name)
            muscle = file.split('_')[1] + '_' + file.split('_')[2]
            muscleNumber = CorrelateChannelData.getMuscleNumber(muscle)
            #get name of muscle
            if muscleNumber == 1 or muscleNumber == 2:
                muscleName = 'M. lateralis'
            else:
                muscleName = 'M. medialis'
            #get leg side information (injured, not injured, strong or weak)
            musc = muscleName.split(' ')[1]
            legData = CorrelateChannelData.getInjurendANdStrongLegSide(name,musc)
            if groupKey == '1':
                if muscleNumber == legData['strong side']:
                    legSideText = 'starken'
                else:
                    legSideText = 'schwachen'  
            else: 
                if muscleNumber == legData['injured side']:
                    legSideText = 'verletzten'
                else:
                    legSideText = 'unverletzten'
            #chosse correct figure
            # fig 1 : lateralis not injured
            if muscleName == 'M. lateralis' and (legSideText != 'verletzten'):
                newGroup = groupKey not in groupsArr1
                if legSideText != 'schwachen' :
                    groupsArr1.append(groupKey)
                fig1 = CorrelateChannelData.addTraceToFigureAndGenerateOwnPlots(fig1,arr_cor,groupKey,newGroup,muscleName,legSideText,name)
            # fig 2 : lateralis  injured
            if muscleName == 'M. lateralis' and (legSideText != 'unverletzten'):
                newGroup = groupKey not in groupsArr2
                if legSideText != 'schwachen':
                    groupsArr2.append(groupKey)
                fig2 = CorrelateChannelData.addTraceToFigureAndGenerateOwnPlots(fig2,arr_cor,groupKey,newGroup,muscleName,legSideText,name)
            # fig 3 : medialis not injured
            if muscleName == 'M. medialis' and (legSideText != 'verletzten'):
                newGroup = groupKey not in groupsArr3
                if legSideText != 'schwachen':
                    groupsArr3.append(groupKey)
                fig3 = CorrelateChannelData.addTraceToFigureAndGenerateOwnPlots(fig3,arr_cor,groupKey,newGroup,muscleName,legSideText,name)
            # fig 4 : medialis injured
            if muscleName == 'M. medialis'and (legSideText != 'unverletzten'):
                newGroup = groupKey not in groupsArr4
                if legSideText != 'schwachen':
                    groupsArr4.append(groupKey)
                fig4 = CorrelateChannelData.addTraceToFigureAndGenerateOwnPlots(fig4,arr_cor,groupKey,newGroup,muscleName,legSideText,name)
            else:
                continue
        
        #save all fugures
        CorrelateChannelData.savePlots(fig1,storingPath+'autocorrelation_8-13_lateralis_NotInjuredSide')
        CorrelateChannelData.savePlots(fig2,storingPath+'autocorrelation_8-13_lateralis_InjuredSide')
        CorrelateChannelData.savePlots(fig3,storingPath+'autocorrelation_8-13_medialis_NotInjuredSide')
        CorrelateChannelData.savePlots(fig4,storingPath+'autocorrelation_8-13_medialis_InjuredSide')

        return fig1,fig2,fig3,fig4
    
    def savePlots(fig:go.Figure,path:str):
        fig.write_html(path+'.html')
        fig.write_image(path+'.png')