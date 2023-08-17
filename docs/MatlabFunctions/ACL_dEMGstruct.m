% Load Delsys dEMG files, preprocess EMG, calculate SNR
% -----------------------------------------------------
% Project: Xue, Jiao (China) dEMG
% --------------------------------------
% SNR: Li et al. 2014, Clin Neurophysiol

clc, clear, close all;

% VM und VL 33s bei 30% MVC (vor und nach Sporttherapie)

% Codes = Subfolders
code = {'01_Xue_VM_re_KG_80%_33sec';'01_Xue_VM_li_KG_80%_33sec';'01_Xue_VL_re_KG_80%_33sec';'01_Xue_VL_li_KG_80%_33sec';'02_Xue_VM_re_KG_80%_33sec';'02_Xue_VM_li_KG_80%_33sec';'02_Xue_VL_re_KG_80%_33sec';'02_Xue_VL_li_KG_80%_33sec'};
xlsCode = {'pre_VM_re';'pre_VM_li';'pre_VL_re';'pre_VL_li';'post_VM_re';'post_VM_li';'post_VL_re';'post_VL_li'};

grundpfad = 'C:\Users\kurzed\Documents\Sportklinik Halle\Delsys dEMG\Stefan Pröger\Sportler\JiXu93\Daten'; cd(grundpfad); % Hauptverzeichnis
ergpfad = 'C:\Users\kurzed\Documents\Sportklinik Halle\Delsys dEMG\Stefan Pröger\Sportler\JiXu93\Bilder'; % Ergebnispfad

% Schleife über Proband (dessen Unterordner: Muskel und Modus)
for i = 1:size(code,1)
    cd([grundpfad '\' code{i}]);
    files = dir('*.mat');
    if isempty(files) == 1
        disp('Keine Daten vorhanden!');
    else
        % Ab hier Verarbeitung der Daten.
        % -------------------------------
        clear D1 D2 EMG tEmg EMGt EMGf snr2 rmsEnvelope filename tMvc F F_tar Fsect t_tar rec derec
        % Laden der Daten, 1: dEMG1.1_EMGSpecs; 2: dEMG1.1_MUSpecs
        filename = getfield(files,{1},'name'); load(filename); D1 = NextEMGDataSpecs; clear NextEMGDataSpecs;
        filename = getfield(files,{2},'name'); load(filename); D2 = NextMUAnalysisSpecs; clear NextMUAnalysisSpecs;
        % Roh-EMG
        EMG = [D1.DecompChData{1} D1.DecompChData{2} D1.DecompChData{3} D1.DecompChData{4}];
        SRe = D2.ContractionChNatF{1}; % sampling rate EMG
        SRf = D2.ContractionChNatF{1}; % sampling rate Force
        T = D2.MaxTime; % Dauer der Messung in Sekunden, T=length(EMG)/SRe;
        tEmg = D2.ContractionChTime{1}; % Zeitvektor(s), tEmg=(0:datlen-1)./SRe
        ende = length(tEmg);
        if ende > 90000
            ende = 90000;
        end
        % Offset-Korrektur und Filter nach Vorgabe von Mello et al 2007, Computer Methods and Programs in Biomedicine
        EMGt = detrend(EMG); % Trend- bzw. Offsetkorrektur
        EMGf = EMGfilt(EMGt,SRe); % bandstop: 50Hz und Vielfache, bandpass: 20-400
        %         % Kontrolldruck gefiltert
        %         figure,subplot(4,1,1),plot(tEmg,EMGf(:,1)); set(gca,'YLim',[-1 1]); ylabel('Ch1 EMG (V)');
        %         subplot(4,1,2),plot(tEmg,EMGf(:,2)); set(gca,'YLim',[-1 1]); ylabel('Ch2 EMG (V)');
        %         subplot(4,1,3),plot(tEmg,EMGf(:,3)); set(gca,'YLim',[-1 1]); ylabel('Ch3 EMG (V)');
        %         subplot(4,1,4),plot(tEmg,EMGf(:,4)); set(gca,'YLim',[-1 1]); ylabel('Ch4 EMG (V)'); xlabel('time (s)');
        bgsig = EMGf(1:4000,:); % background signal
        bgAmp = mean(abs(bgsig)); % mean of the rectified background signal
        % ---------- calculate the SNR ----------
        for i3 = 1:4 % EMG has 4 channels
            recsig(:,i3) = abs(EMGf(12001:32000,i3)); % first 10s 30% MVC
        end
        sigAmp = mean(recsig); % mean of the rectified effective signal
        snr2 = 20*log10(sigAmp./bgAmp);
        [~,indx] = max(snr2);
        
        winlength = 400; overlap = winlength/2; % = 50% Überlappung
        win = window(@rectwin,winlength);
        rmsEnvelope = sig_rgrms(EMGf,win,overlap,1:4); % envelope über gesamte Messzeit
        Act1 = mean(sig_rgrms(EMGf(12001:18000,:),win,overlap,1:4)); % nur die ersten 3s bei 30% MVC
        Act2 = mean(sig_rgrms(EMGf(72001:78000,:),win,overlap,1:4)); % nur die letzten 3s bei 30% MVC
        % Spektrum mit Rechteckfenster über die ersten 3s bei 30% MVC
        for ch = 1:4
            [S,FF,TT] = spectrogram(EMGf(12001:18000,ch),ones(size(EMGf(12001:18000,ch))),0,length(EMGf(12001:18000,ch)),SRe); % kanalweise, ch: channel; TT nur ein Wert
            SS = abs(S.^2); % Quadrierung & Gleichrichtung aller S (spectrogram)
            MPF =(sum(SS.*FF)./sum(SS)); % mean power frequency
            Mnf1(1,ch) = MPF; % Meanfrequenz
        end
        clear S SS FF TT MPF
        % Spektrum mit Rechteckfenster über die letzten 3s bei 30% MVC
        for ch = 1:4
            [S,FF,TT] = spectrogram(EMGf(72001:78000,ch),ones(size(EMGf(72001:78000,ch))),0,length(EMGf(72001:78000,ch)),SRe); % kanalweise, ch: channel; TT nur ein Wert
            SS = abs(S.^2); % Quadrierung & Gleichrichtung aller S (spectrogram)
            MPF =(sum(SS.*FF)./sum(SS)); % mean power frequency
            Mnf2(1,ch) = MPF; % Meanfrequenz
        end
        % Infos zur Messung
        filename = D2.FileName; subject = D2.SubjectID; muside = D2.MuscleName;
        % Kraftverlauf
        tMvc = D2.ContractionChTime{1}; % Zeitvektor (s)
        F = D2.ContractionChData{1}; % Kraftverlauf (%MVC)
        MVC = D2.ContractionChMVC{1}; % MVC in N
        offset = D2.ContractionChOffset{1}; % offset in N
        F_tar = D2.TargetChData{1}; % Kraftvorgabe (%);
        t_tar = D2.TargetChTime{1}; % Zeit Kraftvorgabe (%);
        % MUAPs
        rec(:,1) = D2.ChannelRecruitmentData{1}'; % Rekrutierung
        derec(:,2) = D2.ChannelDerecruitmentData{1}'; % Derekrutierung
        
        MVC = MVC - offset;
        F = (F/100)*MVC; % Rohdaten Kraft
        disp('Tiefpassfiltern mit 20Hz'); F = filth(20,SRf,4,F,'l'); % Tiefpassfiltern mit 20Hz (Baweja et al. 2009, Exp Brain Res)
        F_tar = (F_tar/100)*MVC; % Rohdaten Kraftvorgabe
        Ffilt = filth(1.5,SRf,2,F,'l'); % 1.5 Hz low pass 2nd order (phase corrected) butterworth filter (Roth et al. 2017)
        ggrey = [0.6,0.6,0.6]; % color for raw force trace
        figure('units','normalized','outerposition',[0 0 1 1],'PaperOrientation','landscape'); % full screen & landscape
        subplot(4,2,[1 3 5 7]),yyaxis left,plot(tMvc(1:ende),F(1:ende),'Color',ggrey); hold on,plot(tMvc(1:ende),Ffilt(1:ende),'-r'); set(gca,'YLim',[0 MVC],'YColor','r'); yticks([0 (MVC*0.8) MVC]); set(gca,'yticklabel',num2str(get(gca,'ytick')','%.1f')), ylabel('force (N)'); xlabel('time (s)');
        rectangle('Position',[17 0 11 (MVC*0.8)],'FaceColor',[1 0 0 0.2],'LineStyle','none');
        x = find(tMvc==6); y = find(tMvc==39);
        disp('Offset-Korrektur des Kraftverlaufs');
        Fsect = detrend(Ffilt(x:y)); % Offsetkorrektur (Baweja et al. 2009, Exp Brain Res)
        plot([tMvc(x),tMvc(y)],[Ffilt(x),Ffilt(y)],'bo','linewidth',1.5);
        ttF = tMvc(y) - tMvc(x); % time with target force
        sdF = std(Ffilt(x:y)); % SD, Variabilitätsmaß für Abschnitt des Kraftverlaufs, variability of force control (Park et al. 2016, J Neurophysiol)
        cvF = std(Ffilt(x:y))/mean(Ffilt(x:y)) * 100; % CV of force
        cvF1 = std(Ffilt(x:find(tMvc==17)))/mean(Ffilt(x:find(tMvc==17))) * 100;
        cvF2 = std(Ffilt(find(tMvc==17):find(tMvc==28)))/mean(Ffilt(find(tMvc==6):find(tMvc==28))) * 100;
        cvF3 = std(Ffilt(find(tMvc==28):y))/mean(Ffilt(find(tMvc==28):y)) * 100;
        rmseF = rmse(F_tar(x/2:y/2),Ffilt(x:2:y)); % root mean square error of force, accuracy (Hong et al. 2008, Percept Psychophys; Baweja et al. 2009, Exp Brain Res)
        text(7,(MVC*0.95),strcat('RMSE: ',num2str(rmseF,'%.1f'),'N'));
        text(7,(MVC*0.9),strcat('CV_{force1-3}: ',num2str(cvF,'%.1f'),'%'),'Color','r');
        text( 7,(MVC*0.2),strcat('CV_{force1}: ',num2str(cvF1,'%.1f'),'%'),'Color','r');
        text(18,(MVC*0.2),strcat('CV_{force2}: ',num2str(cvF2,'%.1f'),'%'),'Color','r');
        text(29,(MVC*0.2),strcat('CV_{force3}: ',num2str(cvF3,'%.1f'),'%'),'Color','r');
        
        hold on,yyaxis right,plot(t_tar(1:ende/2),(F_tar(1:ende/2)/MVC*100),'k','linewidth',1.5); set(gca,'XLim',[0 45],'XTick',0:5:45); set(gca,'YLim',[0 100],'YColor','k'); yticks([0 80 100]); ylabel('target force (%MVC)');
        plot([tMvc(tMvc==6),tMvc(y)],[12,12],'b-','linewidth',1.5);
        %legend('raw force','filtered force','begin-end','target force'); legend('boxoff')
        legend({'raw force','filtered force','begin-end','target force'}); legend('boxoff')
        title(cell2mat(code(i,:)),'Interpreter','none');
        % EMG Kanäle (gefiltert)
        subplot(4,2,2),plot(tEmg(1:ende),EMGf(1:ende,1),'b'); set(gca,'XLim',[0 45],'XTick',0:5:45); text(35,0.75,['snr = ' num2str(snr2(1),3) '']); set(gca,'YLim',[-1 1],'YColor','b','yaxislocation','right'); ylabel('ch1 EMG (V)');
        %title(filename,'Interpreter','none');
        %            rectangle('Position',[0 -1 1 2],'FaceColor',[1 0 0 0.2],'LineStyle','none'); % EMG noise
        %            rectangle('Position',[6 -1 10 2],'FaceColor',[1 0 0 0.2],'LineStyle','none'); % EMG signal
        subplot(4,2,4),plot(tEmg(1:ende),EMGf(1:ende,2),'b'); set(gca,'XLim',[0 45],'XTick',0:5:45); text(35,0.75,['snr = ' num2str(snr2(2),3) '']); set(gca,'YLim',[-1 1],'YColor','b','yaxislocation','right'); ylabel('ch2 EMG (V)');
        subplot(4,2,6),plot(tEmg(1:ende),EMGf(1:ende,3),'b'); set(gca,'XLim',[0 45],'XTick',0:5:45); text(35,0.75,['snr = ' num2str(snr2(3),3) '']); set(gca,'YLim',[-1 1],'YColor','b','yaxislocation','right'); ylabel('ch3 EMG (V)');
        subplot(4,2,8),plot(tEmg(1:ende),EMGf(1:ende,4),'b'); set(gca,'XLim',[0 45],'XTick',0:5:45); text(35,0.75,['snr = ' num2str(snr2(4),3) '']); set(gca,'YLim',[-1 1],'YColor','b','yaxislocation','right'); ylabel('ch4 EMG (V)'); xlabel('time (s)');
        % Kanal mit dem größten Signal-Rausch-Verhältnis (Störabstand, % Verhältnis der mittleren Leistung des Nutzsignals zur mittleren Leistung des Störsignals)
        womax = find(snr2 == max(snr2));
        subplot(4,2,womax*2),plot(tEmg(1:ende),EMGf(1:ende,womax),'r'); set(gca,'XLim',[0 45],'XTick',0:5:45); text(35,0.75,['snr = ' num2str(snr2(womax),3) '']); set(gca,'YLim',[-1 1],'YColor','r','yaxislocation','right'); ylabel(['ch' num2str(womax) ' EMG (V)']);
        if womax == 4
            xlabel('time (s)');
        else
        end
        % Kanal mit dem größten Signal-Rausch-Verhältnis (Störabstand, % Verhältnis der mittleren Leistung des Nutzsignals zur mittleren Leistung des Störsignals)
        print(gcf,'-dpdf','-fillpage',[ergpfad '\' (cell2mat([mat2str(i) '_' code(i,:)]))]);
        print('-dmeta','-r600',cell2mat(code(i,:))); % 600dpi im *.emf-Format
        %pause;
        close(gcf);
        Info = [T; {filename}; {subject}; {muside}];
        xlswrite('C:\Users\kurzed\Documents\Sportklinik Halle\Delsys dEMG\dEMG_Xue_Matlab_20190109.xlsx',Info,cell2mat(xlsCode(i,:)),'A1');
        Kraft = [MVC; offset; sdF; cvF; ttF; rmseF; cvF1; cvF2; cvF3];
        xlswrite('C:\Users\kurzed\Documents\Sportklinik Halle\Delsys dEMG\dEMG_Xue_Matlab_20190109.xlsx',Kraft,cell2mat(xlsCode(i,:)),'B1');
        EMGchn = [Act1' Mnf1' Act2' Mnf2' snr2'];
        xlswrite('C:\Users\kurzed\Documents\Sportklinik Halle\Delsys dEMG\dEMG_Xue_Matlab_20190109.xlsx',EMGchn,cell2mat(xlsCode(i,:)),'C1');
    end
end
