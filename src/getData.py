import pandas as pd
from scipy.io import loadmat as loadmat
from mat4py import loadmat as lm
import os
import pathlib
import sys
import numpy as np
sys.path.append(str(pathlib.Path().absolute()))


class GetData():

    # read matlab files
    def loadData(path:str):
        data = loadmat(path)
        if(type(data)==dict):
            return data
        else:
            return None
    
    #structure of data is always equal in NextEMGDataSpecs
    #@jit(nopython=True)
    def parseDataToDataFrameNextEMGDataSpecs(data:dict):
        dataForDataFrame = {
            'Ch 5; VL(L) dEMG': np.array(data["NextEMGDataSpecs"]["DecompChData"][0][0]).flatten(),
            'Ch 6; VL(L) dEMG':np.array(data["NextEMGDataSpecs"]["DecompChData"][1][0]).flatten(),
            'Ch 7; VL(L) dEMG': np.array(data["NextEMGDataSpecs"]["DecompChData"][2][0]).flatten(),
            'Ch 8; VL(L) dEMG': np.array(data["NextEMGDataSpecs"]["DecompChData"][3][0]).flatten(),
            'time': np.array(data["NextEMGDataSpecs"]["DecompChTime"][0][0]).flatten()
        }
        df = pd.DataFrame(dataForDataFrame)

        return df
    
    # get data for MU
    #@jit(nopython=True)
    def parsaDataToDataFrameMUs(data:dict):
        con_list = [[element for element in upperElement] for upperElement in data['NextMUAnalysisSpecs']]
        if(len(con_list[0][0][39])>0):
            dataForDataFrame = {
                'MUSelectID': np.array(con_list[0][0][39]).flatten(),
                'ChannelRecruitmentData': np.array(con_list[0][0][43][0][0]).flatten(),
                'ChannelDerecruitmentData': np.array(con_list[0][0][44][0][0]).flatten()
            }
        else:
            dataForDataFrame = {
                'MUSelectID': [np.nan],
                'ChannelRecruitmentData': [np.nan],
                'ChannelDerecruitmentData': [np.nan]
            }
        
        df = pd.DataFrame(dataForDataFrame)
        return df
    # get contraction data for one channel
    #@jit(nopython=True)
    def parseDataToDataFrameContractionChannelData(data:dict):
        con_list = [[element for element in upperElement] for upperElement in data['NextMUAnalysisSpecs']]
        dataForDataFrame = {
            'ContractionChData': np.array(con_list[0][0][17][0][0]).flatten(),
            'ContractionChTime': np.array(con_list[0][0][18][0][0]).flatten()
        }

        df = pd.DataFrame(dataForDataFrame)
        return df
    
    #finally store data for each patient
    def saveDataInCSV(df:pd.DataFrame,path:str):
        df.to_csv(path)
        return
    
    def getOneFile(loadPath:str,storePath:str,dataType='EMG'):
        #load data
        if(dataType=='EMG'):
            data = lm(loadPath)
            #pars data
            if(data):
                df = GetData.parseDataToDataFrameNextEMGDataSpecs(data=data)
            GetData.saveDataInCSV(df=df,path=storePath)

        elif(dataType=='MU'):
            data = GetData.loadData(path=loadPath)
            df = GetData.parsaDataToDataFrameMUs(data=data)
            GetData.saveDataInCSV(df=df,path=storePath)

        else:
            data = GetData.loadData(path=loadPath)
            df = GetData.parseDataToDataFrameContractionChannelData(data=data)
            GetData.saveDataInCSV(df=df,path=storePath)

        # save data in csv
        return

    def getPaths(folderName:str, subFolder:str, file:str):
        #structure: control_prima_second/name/li_Re/lateralis_medialis/
        # params for sub-folder
        lateralis = 'Vastus lateralis'
        medialis = 'Vastus medialis'

        #for loading
        pathLiLat = folderName + subFolder + '/li/' + lateralis + file
        pathLiMed = folderName + subFolder + '/li/' + medialis + file
        pathReLat = folderName + subFolder + '/re/' + lateralis + file
        pathReMed = folderName + subFolder + '/re/' + medialis + file

        return pathLiLat,pathLiMed,pathReLat,pathReMed
    
    def loadFolderNextEMGDataSpecs(folderName:str):
        fileNameLoad = '/dEMG1.1_EMGSpecs.mat'
        fileNameStore = '/dEMG_EMGSpecs.csv'

        for folder in os.listdir(folderName):
            #get path to for loading matlab files
            loadPathLiLat,loadPathLiMed,loadPathReLat,loadPathReMed = GetData.getPaths(folderName=folderName,subFolder=folder,file=fileNameLoad)
            #get paths to store dataframes
            storePathLiLat,storePathLiMed,storePathReLat,storePathReMed = GetData.getPaths(folderName=folderName,subFolder=folder,file=fileNameStore)

            #get path to store files in datacolleaction
            # store files
            GetData.getOneFile(loadPath=loadPathLiLat,storePath=storePathLiLat)
            GetData.getOneFile(loadPath=loadPathLiMed, storePath=storePathLiMed)
            GetData.getOneFile(loadPath=loadPathReLat,storePath=storePathReLat)
            GetData.getOneFile(loadPath=loadPathReMed,storePath=storePathReMed)

            GetData.getOneFile(loadPath=loadPathLiLat,storePath='./DataCollection/NextEMGDataSpecs/'+folder+'_li_lateralis_data.csv')
            GetData.getOneFile(loadPath=loadPathLiMed, storePath='./DataCollection/NextEMGDataSpecs/'+folder+'_li_medialis_data.csv')
            GetData.getOneFile(loadPath=loadPathReLat,storePath='./DataCollection/NextEMGDataSpecs/'+folder+'_re_lateralis_data.csv')
            GetData.getOneFile(loadPath=loadPathReMed,storePath='./DataCollection/NextEMGDataSpecs/'+folder+'_re_medialis_data.csv')

    #@jit(nopython=True)
    def createAllCSVNextEMGDataSpecs():
        control = './data/01-Kontrolle/'
        acl1 = './data/02-PrimACL/'
        acl2 =  './data/03-SecondACL/'

        GetData.loadFolderNextEMGDataSpecs(control)
        GetData.loadFolderNextEMGDataSpecs(acl1)
        GetData.loadFolderNextEMGDataSpecs(acl2)

        return
    
    def loadFolderNextMUAnalysisSpecs(folderName:str,fileNameStore:str, subfolder:str,datatype:str):
        fileNameLoad = '/dEMG1.1_MUSpecs.mat'


        for folder in os.listdir(folderName):
            #get path to for loading matlab files
            loadPathLiLat,loadPathLiMed,loadPathReLat,loadPathReMed = GetData.getPaths(folderName=folderName,subFolder=folder,file=fileNameLoad)
            #get paths to store dataframes
            storePathLiLat,storePathLiMed,storePathReLat,storePathReMed = GetData.getPaths(folderName=folderName,subFolder=folder,file=fileNameStore)

            print(folderName, subfolder, folder)
            #get path to store files in datacolleaction
            # store files
            GetData.getOneFile(loadPath=loadPathLiLat,storePath=storePathLiLat,dataType=datatype)
            GetData.getOneFile(loadPath=loadPathLiMed, storePath=storePathLiMed,dataType=datatype)
            GetData.getOneFile(loadPath=loadPathReLat,storePath=storePathReLat,dataType=datatype)
            GetData.getOneFile(loadPath=loadPathReMed,storePath=storePathReMed,dataType=datatype)

            GetData.getOneFile(loadPath=loadPathLiLat,storePath='./DataCollection/channelData/NextMUAnalysisSpecs/'+subfolder+folder+'_li_lateralis_data.csv',dataType=datatype)
            GetData.getOneFile(loadPath=loadPathLiMed, storePath='./DataCollection/channelData/NextMUAnalysisSpecs/'+subfolder+folder+'_li_medialis_data.csv',dataType=datatype)
            GetData.getOneFile(loadPath=loadPathReLat,storePath='./DataCollection/channelData/NextMUAnalysisSpecs/'+subfolder+folder+'_re_lateralis_data.csv',dataType=datatype)
            GetData.getOneFile(loadPath=loadPathReMed,storePath='./DataCollection/channelData/NextMUAnalysisSpecs/'+subfolder+folder+'_re_medialis_data.csv',dataType=datatype)

    #@jit(nopython=True)
    def createAllCSVNextMUAnalysisSpecs():
        #define path names
        control = './01-Kontrolle/'
        acl1 = './02-PrimACL/'
        acl2 =  './03-SecondACL/'

        fileNameStoreMU = '/dEMG_MU.csv'
        fileNameStoreCh = '/dEMG_MUSpecsContractionData.csv'

        contraction = 'ContractionData/'
        mu = 'MUs/'

        #create Data for contraction
        GetData.loadFolderNextMUAnalysisSpecs(folderName =control, subfolder=contraction,fileNameStore=fileNameStoreCh,datatype='contraction')
        GetData.loadFolderNextMUAnalysisSpecs(folderName =acl1, subfolder=contraction,fileNameStore=fileNameStoreCh,datatype='contraction')
        GetData.loadFolderNextMUAnalysisSpecs(folderName =acl2, subfolder=contraction,fileNameStore=fileNameStoreCh,datatype='contraction')

        #create Data for Mu
        #create Data for contraction
        GetData.loadFolderNextMUAnalysisSpecs(folderName =control, subfolder=mu,fileNameStore=fileNameStoreMU,datatype='MU')
        GetData.loadFolderNextMUAnalysisSpecs(folderName =acl1, subfolder=mu,fileNameStore=fileNameStoreMU,datatype='MU')
        GetData.loadFolderNextMUAnalysisSpecs(folderName =acl2, subfolder=mu,fileNameStore=fileNameStoreMU,datatype='MU')

        return



            