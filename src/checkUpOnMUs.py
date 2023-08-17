import pandas as pd
from scipy.io import loadmat as lm
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import math
import os 
import sys
import pathlib

sys.path.append(str(pathlib.Path().absolute()))

class PlotMUs():
    def convertInput(arr:list,typeOfArr:str):
        if(typeOfArr == 'int'):
            return(arr[0][0][0][0])
        elif(typeOfArr == 'list'):
            return np.array(arr[0][0]).flatten()
        else:
            return np.array(arr).flatten()
    
    def getMuDataframe(path:str):
        matMUSpecs = lm(path)
        mdata = matMUSpecs['NextMUAnalysisSpecs']
        mdtype = mdata.dtype
        ndata = {n: mdata[n][0, 0] for n in mdtype.names}
        recrutment = PlotMUs.convertInput(ndata['ChannelRecruitmentData'], 'list')
        derecutment = PlotMUs.convertInput(ndata['ChannelDerecruitmentData'],'list')
        mus = PlotMUs.convertInput(ndata['MUSelect'],'list2')
        data = {
            'recrutment':recrutment,
            'derecrutment': derecutment,
            'mus':mus
        }
        df = pd.DataFrame(data)

        return df
    
    def PlotAndSaveRecrutmentToDerecrutment(title:str,path:str,df:pd.DataFrame):
        title = title
        fig = px.scatter(df, x="recrutment",y ="derecrutment",  marginal_y="violin",
           marginal_x="box",template="simple_white")
        
        # store different types
        fig.write_image(path +"recrutmentToDerecrutment/"+title +".jpg")
        fig.write_image( path+"recrutmentToDerecrutment/"+title +".pdf")
        fig.write_html(path +"recrutmentToDerecrutment/"+title +".html")

        return fig
    
    def getTimeStamp(df:pd.DataFrame,value:float):
        end = df.shape[0]
        for i in range(0,end):
            #if value is euqal to the nearest similar value in datafram, return timestamp
            if(df['ContractionChData'].iloc[i] == value):
                return float(df['ContractionChTime'].iloc[i]),float(value)
        return np.nan, np.nan
    
    def getTimeAndValueLists(df:pd.DataFrame,df2:pd.DataFrame, x:str):
        timestampList = []
        valueList = []
        for mu in df[x]:
            time,value = PlotMUs.getTimeStamp(df2,mu)
            if(math.isnan(time)):
                continue
            else:
                timestampList.append(time)
                valueList.append(value)
        return timestampList,valueList
    
    def getTimePlotsOfRecrutmentAndDerecrutment(title: str,path:str,df:pd.DataFrame, df2:pd.DataFrame):
        timestampList, valueList = PlotMUs.getTimeAndValueLists(df, df2,'recrutment')
        timestampList2, valueList2 = PlotMUs.getTimeAndValueLists(df,df2,'derecrutment')

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df2["ContractionChTime"],y=df2["ContractionChData"],mode='lines', name = 'raw force'))
        fig.add_trace(go.Scatter(x=timestampList, y=valueList, mode="markers", name='recrutment'))
        fig.add_trace(go.Scatter(x=timestampList2, y=valueList2, mode="markers", name='derecrutment'))
        fig.update_layout( legend=dict(
                x=0.4,
                y=0.6,
                traceorder="reversed",
                title_font_family="Times New Roman",
                font=dict(
                    family="Courier",
                    size=12,
                    color="black"
                ),
                bgcolor="LightSteelBlue",
                bordercolor="Black",
                borderwidth=2),
                template = 'ggplot2',
                title={
                        'text': title,
                        'x':0.5,
                        'y':0.9, 
                        'xanchor':'center',
                        'yanchor':'top'},
                height=600,width=800

                )
        fig.update_xaxes(title_text = 'Time(s)')
        fig.update_yaxes(title_text="target force (%MVC)")
        fig.update_traces(marker=dict(size=8))

        #save images as different kinds
        fig.write_html(path +"/timeStampsOfRecrutmentAndDerecrutmentOfMUs/"+title +".html")
        fig.write_image(path +"/timeStampsOfRecrutmentAndDerecrutmentOfMUs/"+title +".pdf")
        fig.write_image(path +"/timeStampsOfRecrutmentAndDerecrutmentOfMUs/"+title +".jpg")

        return fig
    
    def getAllPlots(path1:str, path2:str,title, storingPath:str):
        dfMuSpecs = PlotMUs.getMuDataframe(path1)
        dfContraction = pd.read_csv(path2,index_col='Unnamed: 0')

        #get correlation Plot
        PlotMUs.PlotAndSaveRecrutmentToDerecrutment(title,storingPath,dfMuSpecs)
        # get time dependend plots
        PlotMUs.getTimePlotsOfRecrutmentAndDerecrutment(title,storingPath,dfMuSpecs,dfContraction)

    def getPlotsForAllGroups(path1,path2,storingPath):
        #path1: in data to get dEMG1.1_MUSpecs.mat
        #path2: in Datacollection to get csv ContractionData in NextMUAnalysisSpecs
        control = path1 +'01-Kontrolle/'
        prima = path1 +'02-PrimACL/'
        sec = path1 +'03-SecondACL/'


        for folder in os.listdir(prima):
            pathMuSpecs = prima+ folder + "/li/Vastus lateralis/dEMG1.1_MUSpecs.mat"
            title = folder + '_li_lateralis'
            pathContraction = path2 + title + '_data.csv'
            print(pathMuSpecs, pathContraction)
            PlotMUs.getAllPlots(pathMuSpecs,pathContraction,title,storingPath)
        
        for folder in os.listdir(sec):
            pathMuSpecs = sec+ folder + "/li/Vastus lateralis/dEMG1.1_MUSpecs.mat"
            title = folder + '_li_lateralis'
            pathContraction = path2 + title + '_data.csv'
            print(pathMuSpecs, pathContraction)
            PlotMUs.getAllPlots(pathMuSpecs,pathContraction,title,storingPath)
        return