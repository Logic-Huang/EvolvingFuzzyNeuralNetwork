%% Copyright (c) 2018, Plamen P. Angelov and Xiaowei Gu
%% All rights reserved. Please read the "license.txt" for license terms.
%% This code is the parallel computing TEDA clustering algorithm described in:
%==========================================================================================================
%% Gu X., Angelov P.P., Gutierrez G., Iglesias J.A., Sanchis A. (2017) 
%% Parallel Computing TEDA for High Frequency Streaming Data Clustering. 
%% In: Angelov P., Manolopoulos Y., Iliadis L., Roy A., Vellasco M. (eds) Advances in Big Data. 
%% INNS 2016. Advances in Intelligent Systems and Computing, vol 529. Springer, Cham.
%==========================================================================================================
%% Please cite the paper above if this code helps.
%% For any queries about the code, please contact Prof. Plamen P. Angelov and Dr. Xiaowei Gu 
%% {p.angelov,x.gu3}@lancaster.ac.uk
function [C,IDX]=ParallelTEDAClustering(data,NumberofWorkers,Chunksize)
%% Input 
%%   data              -- the observed data matrix; each row is a data sample.
%%   NumberofWorkers   -- the number of workers used for this job.
%%   Chunksize         -- the size of data chunk each worker processes at one time.
%% Output
%%   C	   -- centers of the identified clusters; each row is a center.
%%   IDX   -- cluster indices of data the samples; each row is the index of the data sample in the same row in the input data matrix.
[datas,Ls,W]=data_streams_creator(data,NumberofWorkers,Chunksize);
global M;
M=5;
S=zeros(1,NumberofWorkers);
XX=zeros(1,NumberofWorkers);
accumulatedTime=zeros(1,NumberofWorkers);
N=zeros(1,NumberofWorkers);
miu=zeros(1,NumberofWorkers*W);
for i=1:1:NumberofWorkers
    miu(1,(i-1)*W+1:1:(i)*W)=datas(1,(i-1)*W+1:1:(i)*W);
    S(1,i)=1;
    XX(1,i)=sum(miu(1,(i-1)*W+1:1:(i)*W).^2);
    accumulatedTime(1,i)=1;
    N(i)=1;
end
for j=2:1:Ls
    miu0=[];
    N0=0;
    XX0=[];
    S0=[];
    Change1=zeros(1,NumberofWorkers);
    Change2=zeros(1,NumberofWorkers);
    for i=1:1:NumberofWorkers
        [N(i),S(1:N(i),i),miu(1:N(i),(i-1)*W+1:1:(i)*W),XX(1:N(i),i),accumulatedTime(1:N(i),i),Change1(i)]=TEDAclustering_algorithm(datas(j,(i-1)*W+1:1:(i)*W),N(i),S(1:N(i),i),miu(1:N(i),(i-1)*W+1:1:(i)*W),XX(1:N(i),i),accumulatedTime(1:N(i),i),j);
        age(1:N(i),i)=j-accumulatedTime(1:N(i),i)./S(1:N(i),i);
        [N(i),S(1:N(i),i),miu(1:N(i),(i-1)*W+1:1:(i)*W),XX(1:N(i),i),accumulatedTime(1:N(i),i),Change2(i)]=old_cluster_delete(age(1:N(i),i),N(i),S(1:N(i),i),miu(1:N(i),(i-1)*W+1:1:(i)*W),XX(1:N(i),i),accumulatedTime(1:N(i),i),Chunksize);
        miu0=[miu0;miu(1:N(i),(i-1)*W+1:1:(i)*W)];
        N0=N0+N(i);
        S0=[S0;S(1:N(i),i)];
        XX0=[XX0;XX(1:N(i),i)];
    end
end
[N0,S0,miu0,XX0]=TEDA_clusters_merge_operation(N0,S0,miu0,XX0);
[~,~,miu1,~]=minor_cluster_relocation(N0,S0,miu0,XX0);
[~,C,IDX,~,~]=forming_data_cloud(miu1,data);
end
function [datas,Ls,W]=data_streams_creator(data,SN,Chunksize)
[L,W]=size(data);
T=rem(L,SN*Chunksize);
V=(L-T)/(SN*Chunksize);
for i=1:1:V
    for j=1:1:SN
    datas(((i-1)*Chunksize+1):1:(i*Chunksize),((j-1)*W+1):1:(j*W))=data(((i-1)*SN*Chunksize+(j-1)*Chunksize+1):1:((i-1)*SN*Chunksize+(j)*Chunksize),1:1:W);
    end
end
T1=T/SN;
for j=1:1:SN
    datas(((V)*Chunksize+1):1:(V*Chunksize+T1),((j-1)*W+1):1:(j*W))=data((V*SN*Chunksize+(j-1)*T1+1):1:(V*SN*Chunksize+(j)*T1),1:1:W);
end
Ls=T1+V*Chunksize;
end
function [N,S,miu,XX,accumulatedTime,Change]=TEDAclustering_algorithm(X,N,S,miu,XX,accumulatedTime,time)
Change=0;
[novelty,cluster_selection,S_new,miu_new,XX_new]=data_sample_novelty_judge(X(1,:),N,S,miu,XX);
if novelty==0
    accumulatedTime(cluster_selection,1)=accumulatedTime(cluster_selection,1)+time;
    S(cluster_selection,1)=S_new(cluster_selection,1);
    miu(cluster_selection,:)=miu_new(cluster_selection,:);
    XX(cluster_selection,1)=XX_new(cluster_selection,1);
else
    Change=1;
    [N,S,miu,XX,accumulatedTime]=new_cluster_add(X(1,:),N,S,miu,XX,accumulatedTime,time);
end
end
function [N_new,S_new,miu_new,XX_new]=TEDA_clusters_merge_operation(N,S,miu,XX)
global M;
count=1;
while count~=0
    count=0;
    [S2,seq0]=sort(S,'ascend');
    miu=miu(seq0,:);
    XX=XX(seq0);
    S=S(seq0);
    for i=1:1:N
        seq=[1:1:i-1,i+1:1:N];
        distance=zeros(1,N-1);
        for j=1:1:N-1
            distance(j)=pdist2(miu(i),miu(seq(j)));
        end
        [~,seq2]=sort(distance,'ascend');
        miu1=miu(seq(seq2),:);
        XX1=XX(seq(seq2));
        S1=S(seq(seq2));
        for j=1:1:N-1
            [eccentricity1,~,~,~]=eccentricity_calculator(miu(i,:),S1(j),miu1(j,:),XX1(j));
            [eccentricity2,~,~,~]=eccentricity_calculator(miu1(j,:),S(i),miu(i,:),XX(i));
            if eccentricity1<(M)&&eccentricity2<(M)
                count=1;
                SE=1:1:N;
                seq3=find(SE~=seq(seq2(j)));
                XXX=XX(seq3);
                mmm=miu(seq3,:);
                SS=S(seq3);
                SS(i)=S(i)+S(seq(seq2(j)));
                mmm(i,:)=S(i)/SS(i)*miu(i,:)+S(seq(seq2(j)))/SS(i)*miu(seq(seq2(j)),:);
                XXX(i)=S(i)/SS(i)*XX(i)+S(seq(seq2(j)))/SS(i)*XX(seq(seq2(j)));
                N=N-1;
                XX=XXX;
                miu=mmm;
                S=SS;
                break
            end
        end
        if count==1
        break
        end
    end
end
N_new=N;
S_new=S;
miu_new=miu;
XX_new=XX;
end
function [novelty,cluster_selection,S_new,miu_new,XX_new]=data_sample_novelty_judge(input,N,S,miu,XX)
global M;
S_new=S;
miu_new=miu;
XX_new=XX;
count=0;
eccentricity=zeros(N,1);
for i=1:1:N
    [eccentricity(i),S_new(i),miu_new(i,:),XX_new(i)]=eccentricity_calculator(input,S(i),miu(i,:),XX(i));
    if eccentricity(i)<(M)
        count=count+1;
    end
end
if count==0
    novelty=1;
    cluster_selection=0;
else
    novelty=0;
    [a,cluster_selection]=min(eccentricity);
end
end
function [eccentricity,s_new,miu_new,XX_new]=eccentricity_calculator(data,s,miu,XX)
s_new=s+1;
miu_new=1/s_new*data+s/s_new*miu;
XX_new=XX*s/s_new+1/s_new*sum((data).^2);
pix=(sum((data-miu_new).^2)+XX_new-sum((miu_new).^2));
pisum_new=(XX_new-sum((miu_new).^2));
eccentricity=pix/pisum_new;
end
function [N_new,S_new,miu_new,XX_new,accumulatedTime_new]=new_cluster_add(data,N,S,miu,XX,accumulatedTime,time)
N_new=N+1;
S_new=[S;1];
miu_new=[miu;data];
XX_new=[XX;sum(data.^2)];
accumulatedTime_new=[accumulatedTime;time];
end
function [N_new,S_new,miu_new,XX_new,accumulatedTime_new,change]=old_cluster_delete(Age,N,S,miu,XX,accumulatedTime,Chunksize)
aver_Age=mean(Age);
std_Age=std(Age);
count=0;
Tar=[];
for i=1:1:N
    if Age(i)>(aver_Age+3*std_Age)&&Age(i)>Chunksize
        count=count+1;
        Tar(count)=i;
    end
end
if count>0
    change=1;
    N_new=N-count;
    count2=0;
    for i=1:1:N
        count1=0;
        for j=1:1:count
            if i==Tar(j)
              count1=count1+1; 
            end
        end 
        if count1==0
            count2=count2+1;
    S_new(count2,1)=S(i);
    miu_new(count2,:)=miu(i,:);
    XX_new(count2,1)=XX(i);
    accumulatedTime_new(count2,1)=accumulatedTime(i);
        end
    end
else
    change=0;
    S_new=S;
    miu_new=miu;
    XX_new=XX;
    accumulatedTime_new=accumulatedTime;
    N_new=N;
end
end
function [N1,S1,miu1,XX1]=minor_cluster_relocation(N0,S0,miu0,XX0)
S_thre=sum(S0)/N0/5;
seq1=find(S0<S_thre);
seq2=find(S0>=S_thre);
L1=length(seq1);
L2=length(seq2);
N1=L2;
S1=S0(seq2);
miu1=miu0(seq2,:);
XX1=XX0(seq2,:);
for i=1:1:L1
    distance=zeros(L2,1);
    for j=1:1:L2
        distance(j)=pdist([miu0(seq1(i),:);miu0(seq2(i),:)],'euclidean');
    end
    [a,b]=min(distance);
     miu1(b,:)=S1(b)/(S1(b)+S0(seq1(i)))*miu1(b,:)+S0(seq1(i))/(S1(b)+S0(seq1(i)))*miu0(seq1(i),:);
     XX1(b,:)=S1(b)/(S1(b)+S0(seq1(i)))*XX1(b,:)+S0(seq1(i))/(S1(b)+S0(seq1(i)))*XX0(seq1(i),:);
     S1(b)=S1(b)+S0(seq1(i));
end
end
function [C,center,IDX,Support,LocalX]=forming_data_cloud(centre,data)
dist=pdist2(data,centre,'euclidean');
W=length(centre(1,:));
[L,C]=size(dist);
[~,IDX]=min(dist,[],2);
LocalX=zeros(C,1);
Support=zeros(C,1);
center=zeros(C,W);
for i=1:1:C
   seq=find(IDX==i);
   Support(i)=length(seq);
   LocalX(i)=mean(sum((data(seq,:).^2),2));
   center(i,:)=mean(data(seq,:),1);
end
end