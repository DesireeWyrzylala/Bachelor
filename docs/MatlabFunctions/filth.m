function correct = filth(a,b,c,data1,f)

% function [data]=filth(a,b,c,data1,f)
% high pass of low pass filter (f= 'h' of 'l')
% zie filt (low pass)
% opgegeven met inputvariabelen a,b,c en data filtert de routine de
% data rechtstreeks;
% a= afsnijfrequentie
% b= samplefrequentie
% c= orde (2 of 4)

if f=='h'
	[B,A]=butter(c,(2*a)/b,'high');
end
if f=='s'
	[B,A]=butter(c,(2*a)/b,'stop');
end
if f=='l'
	[B,A]=butter(c,(2*a)/b);
end

[~,n]=size(data1);
for i=1:n
   correct(:,i)=filtfilt(B,A,data1(:,i));
end
