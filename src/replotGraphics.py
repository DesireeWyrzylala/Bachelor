import pandas as pd
import numpy as np
from plotly.subplots import make_subplots
import plotly.graph_objects as go
from scipy.signal import butter,filtfilt
from scipy import signal
from scipy.io import loadmat as lm
from sklearn.metrics import mean_squared_error
from math import sqrt

#add absolute path
import pathlib
import sys
sys.path.append(str(pathlib.Path().absolute()))


class ReplotGraphics():
  
    def readFileAndParseToDataFrame(path:str,isCSV:bool):
        #if data file typ is csv
        if(isCSV):
            df = pd.read_csv(path, index_col='Unnamed: 0')
        else:
            dfIN = pd.read_excel(path, skiprows=2)
            df = dfIN[:30]
        return df
    
    ##excel file##
    def readFileAndGetSheetNames(path:str):
        excelFile = pd.ExcelFile(path)
        sheetNames = excelFile.sheet_names[2:]

        return sheetNames
    
    def getDataFrameFromOneSheet(sheetName:str,path:str):
        df = pd.ExcelFile(path).parse(sheet_name=sheetName)
        df.drop('Unnamed: 0',axis=1,inplace=True)
        return df
    
    def saveDataFrame(df:pd.DataFrame,outPath:str):
        df.to_csv(outPath)
        return
    
    def readAndSaveAllSheets(path:str):
        sheetNames = ReplotGraphics.readFileAndGetSheetNames(path=path)

        for name in sheetNames:
            #get dataframe for each sheet
            df = ReplotGraphics.getDataFrameFromOneSheet(sheetName=name,path=path)
            ReplotGraphics.saveDataFrame(df=df,outPath='./DataCollection/mvcExcelData/'+name+'.csv')

    #plot data
    def findIndex(pos:int, arr:list):
        idx = arr.index(pos)
        return idx
    
    #calculate snr
    def getSNR(emgf):
        bgsig = emgf[0:4000] #background signal
        bgAmp = np.mean(abs(bgsig))
        
        snr1 = abs(emgf[12000:32000]) #first ten seconds

        sigAmp = np.mean(snr1)
        snr2 = round(20*np.log10(sigAmp/bgAmp),1)

        return snr2
    
    def getRMSE(x,y,fTar,fFilt):
        rmse = round(sqrt(mean_squared_error(fTar[round(x/2):round(y/2)], fFilt[x:y:2])),1)
        return rmse
    
    def rmse(data, estimate):
        output = np.sqrt(np.sum((data.ravel() - estimate.ravel()) ** 2) / np.size(data))
        return output
    
    def filth(a, b, c, data1, f):
        if f == 'h':
            B, A = butter(c, (2*a)/b, 'high')
        elif f == 's':
            B, A = butter(c, (2*a)/b, 'stop')
        elif f == 'l':
            B, A = butter(c, (2*a)/b)
        
        #filtfilt needs array
        correct = filtfilt(B, A, data1)
    
        return correct
    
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
    ##connect sheet plot with channel  plots and store to pdf##
    def plotAll(title,pathEMGSpecs, pathMUSpecs, matMUSpecs):
        #read data
        dataEMGSpecs = pathEMGSpecs
        dfEMGSpecs = pd.read_csv(dataEMGSpecs, index_col='Unnamed: 0')

        dataMUSpecs = pathMUSpecs
        dfMUSpecs = pd.read_csv(dataMUSpecs,index_col='Unnamed: 0')
        #secondFile = loadmat(matMUSpecs)
        #convert matlabfile
        mat = lm(matMUSpecs)
        mdata = mat['NextMUAnalysisSpecs']
        mdtype = mdata.dtype
        secondFile = {n: mdata[n][0, 0] for n in mdtype.names}

        title = title

        if len(dataEMGSpecs)< 1 or len(dataEMGSpecs) <1 :
            return False

        #raw data
        #sre = secondFile["NextMUAnalysisSpecs"]["ContractionChNatF"]# sampling rate EMG
        #srf = secondFile["NextMUAnalysisSpecs"]["ContractionChNatF"]# sampling rate force
        #tMax = secondFile["NextMUAnalysisSpecs"]["MaxTime"]
        #tEMG = secondFile["NextMUAnalysisSpecs"]["ContractionChTime"]

        #get params for raw data Version 2
        sre = secondFile["ContractionChNatF"][0][0][0][0]# sampling rate EMG
        srf = secondFile["ContractionChNatF"][0][0][0][0]# sampling rate force
        tMax = secondFile["MaxTime"][0][0]
        tEMG = np.array(secondFile["ContractionChTime"][0][0]).flatten()

        emg = [dfEMGSpecs['Ch 5; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 6; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 7; VL(L) dEMG'].to_list(),dfEMGSpecs['Ch 8; VL(L) dEMG'].to_list()]
        ende = len(tEMG)
        if ende > 90000:
            ende = 90000
        emgt = signal.detrend(emg)
        emgf = ReplotGraphics.EMGfilt([emgt,sre])

        # get snr for each entry in emgf
        snr= []
        for i in range(len(emgf)):
            snr.append(ReplotGraphics.getSNR(emgf[i]))

        rawForceData = dfMUSpecs['ContractionChData'].to_list()
        tMvc = dfMUSpecs['ContractionChTime'].tolist()
        #mvc = secondFile["NextMUAnalysisSpecs"]["ContractionChMVC"]
        #offset = secondFile["NextMUAnalysisSpecs"]["ContractionChOffset"]
        #fTar = np.array(secondFile["NextMUAnalysisSpecs"]["TargetChData"]).flatten()
        #tTar = np.array(secondFile["NextMUAnalysisSpecs"]["TargetChTime"]).flatten()

        #Version 2
        mvc = secondFile["ContractionChMVC"][0][0][0][0]
        offset = secondFile["ContractionChOffset"][0][0][0][0]
        fTar = np.array(secondFile["TargetChData"][0][0]).flatten()
        tTar = np.array(secondFile["TargetChTime"][0][0]).flatten() ## calculations
        
        mvc = mvc - offset
        f = [((x/100)*mvc) for x in rawForceData] #filtered data
        f = ReplotGraphics.filth(20,srf,4,f,'l') #Tiefpassfiltern
        fTar = [((x/100)*mvc) for x in fTar]
        fFilt =  ReplotGraphics.filth(1.5,srf,2,f,'l')
        
        ##cv and rmse
        start = ReplotGraphics.findIndex(6,tMvc)
        end = ReplotGraphics.findIndex(30.5,tMvc)

        ## standartabweichung berechnen mit: np.std(list)
        cvF = round(np.std(fFilt[start:end])/np.mean(fFilt[start:end])* 100,1)
        cvF1 = round(np.std(fFilt[start:ReplotGraphics.findIndex(17,tMvc)])/np.mean(fFilt[start:ReplotGraphics.findIndex(17,tMvc)])* 100,1)
        cvF2 = round(np.std(fFilt[ReplotGraphics.findIndex(17,tMvc):ReplotGraphics.findIndex(28,tMvc)])/np.mean(fFilt[start:ReplotGraphics.findIndex(28,tMvc)])* 100,1)
        cvF3 = round(np.std(fFilt[ReplotGraphics.findIndex(28,tMvc):end])/np.mean(fFilt[ReplotGraphics.findIndex(28,tMvc):end])* 100,1)
        rmse = ReplotGraphics.getRMSE(x=start,y=end,fTar=fTar,fFilt=fFilt)

        ##Plot 
        xEMGSpecs= dfEMGSpecs['time']
        yEMGSpecs = ['Ch 5; VL(L) dEMG','Ch 6; VL(L) dEMG','Ch 7; VL(L) dEMG','Ch 8; VL(L) dEMG']

        fig = make_subplots(rows= 4, cols=2, vertical_spacing=0.05,specs=[[{"secondary_y": True,"rowspan":4},{"secondary_y": True}],[{"secondary_y": True},{"secondary_y": True}],[{"secondary_y": True},{"secondary_y": True}],[{"secondary_y": True},{"secondary_y": True}]])
        # dEMG Plot
        fig.add_trace(go.Scatter(x = tMvc, y= fFilt, name="filterd force", mode="lines",showlegend=True,line=dict(color='red')), secondary_y=False, row=1, col=1)
        fig.add_trace(go.Scatter(x=tMvc, y=rawForceData,name = "raw force",mode="lines",showlegend=True,line=dict(color='grey',width=0.5)),secondary_y=True, row=1, col=1)
        fig.add_trace(go.Scatter(x=[0,3,6,39,42,45],y=[0,0,80,80,0,0], name="target force", mode="lines",showlegend=True,line=dict(color='black')), secondary_y=True, row=1, col=1)
        fig.add_trace(go.Scatter(x = [6,39], y= [10,10], mode="lines",showlegend=False,line=dict(color='blue')), secondary_y=True, row=1, col=1)

        #add start and end point
        startToEndX = [6,39]
        starty = list(dfMUSpecs["ContractionChData"].where(dfMUSpecs["ContractionChTime"]== startToEndX[0]).dropna())
        endY = list(dfMUSpecs["ContractionChData"].where(dfMUSpecs["ContractionChTime"]== startToEndX[1]).dropna())
        fig.add_trace(go.Scatter(x=startToEndX,y=starty + endY,mode='markers',marker=dict(size=10,color="blue",symbol="circle-open",line=dict(width=2)),name = "begin-end"),secondary_y=True, row=1, col=1)

        #add bar
        fig.add_trace(go.Bar(x=[(17+28)/2],y=[80],showlegend=False, width=11,marker=dict(color='rgb(240, 190, 190)')),secondary_y=True, row=1, col=1)


        #CHANNEL PLOTS  
        for i in range(1, 5):
            fig.add_trace(go.Scatter(x=xEMGSpecs, y=dfEMGSpecs[yEMGSpecs[i-1]], mode='lines',showlegend=False,line=dict(color='lightblue')), i,2)
            fig.update_yaxes(range=[-1,1],title_text = 'ch' + str(i) + ' dEMG(V)',row=i,col=2,side='right')
            fig.update_xaxes(matches='x',col=2)

        #update legend and title
        fig.update_layout(title={'text': title,'x':0.5,'y':0.99, 'xanchor':'center','yanchor':'top'},height=800,width=1100,legend=dict(
                x=0.5,      # Legendenposition horizontal (0=links, 1=rechts)
                y=1.0,      # Legendenposition vertikal (0=unten, 1=oben)
                xanchor='center',  # Legendenanker horizontal (left, center, right)
                yanchor='top',     # Legendenanker vertikal (bottom, middle, top)
                traceorder='normal'  # Reihenfolge der Legendenitems (normal=gleiche Reihenfolge wie Traces)
        ),xaxis1=dict(showgrid=False, zeroline=False),yaxis1=dict(showgrid=False, zeroline=False))
        #annotation over plot
        fig.add_annotation(x=0.05,y=1.05,xref='paper',yref='paper',text='RMSE: ' + str(rmse) + ' N',showarrow=False,font=dict(size=14))
        fig.add_annotation(x=0.05,y=1.1,xref='paper',yref='paper',text='CV_{force1-3}: ' + str(cvF) + ' %',showarrow=False,font=dict(size=14))

        #add annotations for first plot
        fig.add_annotation(x=10,y=50,text='CV_{force 1}: ' + str(cvF1) + ' %',showarrow=False,font=dict(size=12,color='rgb(200, 0, 0)'),xref='x',yref='y',col=1, row=1)
        fig.add_annotation(x=23,y=25,text='CV_{force 2}: ' + str(cvF2) + ' %',showarrow=False,font=dict(size=12,color='rgb(200, 0, 0)'),xref='x',yref='y2',col=1, row=1)
        fig.add_annotation(x=36,y=50,text='CV_{force 3}: ' + str(cvF3) + ' %',showarrow=False,font=dict(size=12,color='rgb(200, 0, 0)'),xref='x',yref='y2',col=1, row=1)
        fig.update_xaxes(title_text = 'Time(s)',col=1,tickmode='array')
        fig.update_yaxes(title_text="target force (%MVC)",secondary_y=True,col=1)
        fig.update_yaxes(title_text="force (N)",secondary_y=False,col=1)

        #update x axes in second colum
        fig.update_xaxes(title = "Time (s)" ,range=[0,45], col=2, row=4)

        #add annotation for channel plots
        fig.add_annotation(x=40,y=0.9,text='snr = ' + str(snr[0]) ,showarrow=False,font=dict(size=12),xref='x',yref='y',col=2, row =1)
        fig.add_annotation(x=40,y=0.9,text='snr = ' + str(snr[1]) ,showarrow=False,font=dict(size=12),xref='x',yref='y',col=2, row =2)
        fig.add_annotation(x=40,y=0.9,text='snr = ' + str(snr[2]) ,showarrow=False,font=dict(size=12),xref='x',yref='y',col=2, row =3)
        fig.add_annotation(x=40,y=0.9,text='snr = ' + str(snr[3]) ,showarrow=False,font=dict(size=12),xref='x',yref='y',col=2, row =4)
        ##trace with highest snr will be red
        maxSnrIdx = snr.index(max(snr))+1
        fig.update_traces(line=dict(color='rgb(215,55,55)'),col = 2, row=maxSnrIdx)
        return fig