#https://towardsdatascience.com/fourier-transform-the-practical-python-implementation-acdd32f1b96a
#relates the time domain of a signal to its frequency domain, where the frequency domain contains the information about the sinusoids (amplitude, frequency, phase) that construct the signal
import numpy as np
import pandas as pd
import os
from scipy.fft import rfft
from scipy.fft import  rfftfreq
import plotly.graph_objs as go
from scipy.signal import butter,lfilter
import matplotlib.pyplot as plt
import sys
sys.path.append('./')
from mesaureComplexity import getGeneralDataForDataFrame

class FastFourierTransformation():
    def butterLowpass(cutoff, fs, order=5):
        nyq = 0.5 * fs
        normalCutoff = cutoff / nyq
        b, a = butter(order, normalCutoff, btype='low', analog=False)
        return b, a
    
    def filter(data, cutoff, fs, order=5):
        b, a = FastFourierTransformation.butterLowpass(cutoff, fs, order=order)
        y = lfilter(b, a, data)
        return y
    
    def amplitude(signal:list, N: int):
        fourier = rfft(signal)
        return 2*np.abs(fourier)/N
    
    def phase(fourier:list,degree=False):
        return np.angle(fourier, deg=degree)
    
    def frequenComponents(N:int, samplingRate:float):
        timeStep = 1.0/samplingRate
        frequencyAxis = rfftfreq(N,d=timeStep)
        return frequencyAxis
    
    def getTimeSlotArr(arr:list, timeList:list,start:float=8.0, stop:float=13.0):
        idxStart = timeList.index(start)
        idxEnd = timeList.index(stop)
        arrNew = list(arr[idxStart:idxEnd+1])
        return arrNew
    
    def getTitle(file:str):
        name = file.split('_')[0]
        side= ''
        if file.split('_')[1] == 'li':
            side = 'links'
        else:
            side = 'rechts'
        injurendSide = getGeneralDataForDataFrame.getInjurendANdStrongLegSide(name)['injured side']
        group = getGeneralDataForDataFrame.getGroupOfResearch(name)
        if group == 1:
            side += ' (Kontrollgruppe)'
        elif injurendSide == side:
            side += ' (verletzte Seite)'
        else:
            side += ' (unverletzte Seite)'

        title = 'Spectrum von '+name + ','+ side

        return title
    
    def plotFFT(title:str,x:list,y:list,group:str):
        colors = {
            '1': 'darkolivegreen',
            '2': 'dodgerblue',
            '3': 'firebrick'
        }
        #x-Axis =  frequency components, y-axis represent the amplitudes of sinusoids after normalizing
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x,y=y,marker = dict(color = colors[group]), mode = 'lines'))
        fig.update_layout( 
            template = 'ggplot2',
            title={
                    'text': title,
                    'y':0.95, 
                    'xanchor':'center',
                    'yanchor':'top'},
            height=400,width=1000
            )
        fig.update_xaxes(title_text = 'Frequenz [Hz]', range=[0,30])
        fig.update_yaxes(title_text='Amplitude', range=[0,1])
        fig.update_traces(marker=dict(size=12,
                                opacity=0.8,
                                line=dict(width=2,
                                            color='DarkSlateGrey'),
                                ),
                    selector=dict(mode='markers'))
        


        # fig2, ax = plt.subplots(1,1, figsize = [24,6])
        # ax.plot(x,y)
        # ax.set_xlabel('freq')
        # ax.set_ylabel('amplitude')



        return fig
    
    def plotAllFFT(pathMUSpecs:str, start:float = 8.0, stop:float = 13.0, filterLevel:float = 0.0):
        for file in os.listdir(pathMUSpecs):
            #read data
            dataMUSpecs = pathMUSpecs +'/' + file
            dfMUSpecs = pd.read_csv(dataMUSpecs,index_col='Unnamed: 0')

            #get force signal
            rawForceData = dfMUSpecs['ContractionChData'].to_list()
            #get force signal for special time slot
            timeList = dfMUSpecs['ContractionChTime'].to_list()
            signal_temp = FastFourierTransformation.getTimeSlotArr(rawForceData,timeList,start,stop)
            signal = (signal_temp - np.mean(signal_temp))/np.std(signal_temp) #normalisierung, verändert nur Skalierung der y-Achse
            title = FastFourierTransformation.getTitle(file=file)

            #filter values
            if filterLevel > 0.0:
                #Setting standard filter requirements.
                order = 6
                fs = 2000.0       
                cutoff = filterLevel 
                signal = FastFourierTransformation.filter(data=signal,cutoff=cutoff,fs=fs,order=order)
                title = FastFourierTransformation.getTitle(file=file) +' Tiefpassfilter '+ str(filterLevel)+' Hz'


            #fft
            #to get the actual amplitudes of the spectrum, we have to normalize the output of (fft) by N/2 the number of samples
            normalizedFourier = FastFourierTransformation.amplitude(signal=signal, N=len(signal))
            #To get the frequency components (x-axis), you can use (fftfreq) from the scipy package. 
            #This method needs the number of samples (N) and the sampling rate as input arguments. 
            # And it returns a frequency axis with N frequency components
            frequencyAxis = FastFourierTransformation.frequenComponents(len(signal),samplingRate=2000.0)

            #plot graphics
            group = str(getGeneralDataForDataFrame.getGroupOfResearch( file.split('_')[0]))
            fig = FastFourierTransformation.plotFFT(title=title,x=frequencyAxis[1:],y=normalizedFourier[1:],group=group)

            # fig2, ax = plt.subplots(1,1, figsize = [24,6])
            # duration = len(signal)/2000.0
            # x = np.arange(8,duration+8, 1/2000)
            # y=signal
            # ax.plot(x,y)
            # ax.set_xlabel('time')
            # ax.set_ylabel('signal')

            fig.show()
            #store graphic
            titleForStoring = title.replace(' ', '_')
            print(titleForStoring)
            fig.write_html('../../DataCollection/Plots/fft/'+titleForStoring+'.html')
            fig.write_image('../../DataCollection/Plots/fft/'+titleForStoring+'.png')
            #fig.savefig('../../DataCollection/Plots/fft/'+titleForStoring+'.pdf')
        return
    
    def getAmplitudeAndFrequenzForOneSignal(rawForceData:list,timeList:list,start:float = 8.0, stop:float = 13.0, filterLevel:float = 0.0):
        signal_temp = FastFourierTransformation.getTimeSlotArr(rawForceData,timeList,start,stop)
        signal = (signal_temp - np.mean(signal_temp))/np.std(signal_temp)
        if filterLevel > 0.0:
            #Setting standard filter requirements.
            order = 6
            fs = 2000.0       
            cutoff = filterLevel 
            signal = FastFourierTransformation.filter(data=signal,cutoff=cutoff,fs=fs,order=order)
        amplitude = FastFourierTransformation.amplitude(signal=signal, N=len(signal))[1:]
        frequencyAxis = FastFourierTransformation.frequenComponents(len(signal),samplingRate=2000.0)[1:]

        return frequencyAxis,amplitude

            