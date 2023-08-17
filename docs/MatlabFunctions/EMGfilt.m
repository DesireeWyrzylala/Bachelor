function emgf = EMGfilt(varargin)
% emgf = EMGfilt(emg,fs) calculate the filtered EMG signal
% fs default = 2000

% modifiziert nach Mello et al 2007, Computer Methods and Programs in Biomedicine

% Notch-Filter für gerade und ungerade Oberwellen (obwohl bei manchen
% Störungen häufiger ungerade Oberwellen auftreten)

%durch die Funktion FILTFILT verdoppelt sich die Anzahl der Ordnung der
%Filter - Filter mit 2. Ordnung wird in "BUTTER"-Funktion nur mit 1.
%Ordnung angegeben

error(nargchk(1,2,nargin))
x = varargin{1};

if nargin == 1
    fs = 2000;
else
    fs = varargin{2};
end

% ---------- BUTTERWORTH filters high-pass and low-pass ---------- %
HPorder = 2;        % Order of the high-pass filter
LPorder = 8;        % Order of the low-pass filter
%HPcut = 10;         % Cut-frequency of the high-pass filter - ORIGINAL
HPcut = 20;
LPcut = 400;        % Cut-frequency of the low-pass filter
[B1 A1] = butter(HPorder,HPcut/(fs/2),'high');
[B2 A2] = butter(LPorder,LPcut/(fs/2));
% ---------- BUTTERWORTH filters high-pass and low-pass ---------- %

% ---------- BUTTERWORTH filters stop-band ---------- %
[ b_50  a_50] = butter(1,[ 49/(fs/2)  51/(fs/2)],'stop');
[b_100 a_100] = butter(1,[ 99/(fs/2) 101/(fs/2)],'stop');
[b_150 a_150] = butter(1,[149/(fs/2) 151/(fs/2)],'stop');
[b_200 a_200] = butter(1,[199/(fs/2) 201/(fs/2)],'stop');
[b_250 a_250] = butter(1,[249/(fs/2) 251/(fs/2)],'stop');
[b_300 a_300] = butter(1,[299/(fs/2) 301/(fs/2)],'stop');
[b_350 a_350] = butter(1,[349/(fs/2) 351/(fs/2)],'stop');
% ---------- BUTTERWORTH filters stop-band ---------- %

% ---------- RESULTING Filter ---------- %
b = conv(conv(conv(conv(conv(conv(conv(conv(b_50,b_100),b_150),b_200),b_250),b_300),b_350),B1),B2);
a = conv(conv(conv(conv(conv(conv(conv(conv(a_50,a_100),a_150),a_200),a_250),a_300),a_350),A1),A2);
% ---------- RESULTING Filter ---------- %

% ---------- BIDIRECTIONAL (zero phase) filtering ---------- %
emgf = filtfilt(b,a,x);
% ---------- BIDIRECTIONAL (zero phase) filtering ---------- %