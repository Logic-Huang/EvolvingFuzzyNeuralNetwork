%% Copyright (c) 2018, Plamen P. Angelov and Xiaowei Gu

%% All rights reserved. Please read the "license.txt" for license terms.

%% This code is the hypercube-based clustering algorithm described in:
%==========================================================================================================
%% X. Gu, "Self-organising Transparent Learning System," Phd Thesis, Lancaster University, 2018.
%==========================================================================================================
%% Please cite the paper above if this code helps.

%% For any queries about the code, please contact Prof. Plamen P. Angelov and Mr. Xiaowei Gu
%% {p.angelov,x.gu3}@lancaster.ac.uk

%% Programmed by Xiaowei Gu
function [IDX,C]=HyperCubeClustering(data,Granularity,Mode)
%% Mode
%% 'offline'      -- executes the offline hypercube clustering algorithm with the static data.
%% 'online'       -- executes the online hypercube clustering algorithm with the streaming data.

%% Input
%% data           -- the input data, each row is a data sample
%% Granularity    -- the granularity for data space segmentation
%% Mode           -- the operating mode of the algorithm


%% Output
%%   C	         -- centers of the identified clusters; each row is a center.
%%   IDX         -- cluster indices of data the samples; each row is the index of the data sample in the same row in the input data matrix.


if strcmp(Mode,'offline')==1
    [IDX,C]=HyperCube_offline(data,Granularity);
end
if strcmp(Mode,'online')==1
    [IDX,C]=HyperCube_online(data,Granularity);
end
end
function [IDX,C]=HyperCube_online(data,Granularity)
[L,W]=size(data);
NumberofSigma=3;
Distancetype='euclidean';
X_global=zeros(1,W);
mean_global=zeros(1,W);
datain=zeros(L,W);
Index=zeros(L,W);
Hyperlist=[];
Hypermean=[];
HyperX=[];
HyperSupport=[];
NH=0;
for k=1:1:L
    [datain(k,:),mean_global,X_global]=data_standardization(data(k,:),mean_global,X_global,k,W);
    [Index(k,:)]=HyperCube_Index(datain(k,:),Granularity,NumberofSigma,W);
    [Hyperlist,Hypermean,HyperX,HyperSupport,NH]=HyperCube_assign(Index(k,:),data(k,:),Hyperlist,Hypermean,HyperX,HyperSupport,NH,k);
end
X_global=sum(X_global);
[Hyper_MMtypicality]=HyperCube_MMtypicality(Hypermean,HyperSupport,NH,mean_global,X_global,'euclidean');
[ModelNumber,Center,~]=Hypercube_centre_detection2(Hyper_MMtypicality,Hypermean,Hyperlist,NH,Granularity,W);
[Mode_mean,~,Mode_support]=HyperCube_datacloud_parameters_calculator(ModelNumber,Center,Hypermean,HyperX,HyperSupport,NH,W,Distancetype);
[~,center]=small_clouds_filters2(Mode_mean,Mode_support);
[~,C,IDX,~,~]=forming_data_cloud(center,data);
end
function [ModelNumber,center]=small_clouds_filters2(Mode_mean,Mode_support)
threshold=mean(Mode_support)/3;
seq=find(Mode_support>threshold);
ModelNumber=length(seq);
center=Mode_mean(seq,:);
end
function [datain,mean_global_new,X_global_new]=data_standardization(data,mean_global,X_global,k,W)
if k==1
    mean_global_new=data;
    X_global_new=(data.^2);
    datain=ones(1,W);
end
if k>1
    mean_global_new=(k-1)/k*mean_global+data/k;
    X_global_new=(k-1)/k*X_global+(data.^2)/k;
    datain=(data-mean_global_new)./sqrt(X_global_new-(mean_global_new.^2));
end
end
function [Index]=HyperCube_Index(datain,N,NumberofSigma,W)
Interval=2*NumberofSigma/N;
Index=zeros(1,W);
for i=1:1:W
    for j=1:1:N
        if datain(i)>=-1*NumberofSigma+(j-1)*Interval&&datain(i)<-1*NumberofSigma+j*Interval
            Index(i)=j;
            break;
        end
        if datain(i)<-1*NumberofSigma
            Index(i)=1;
            break;
        end
        if datain(i)>NumberofSigma
            Index(i)=N;
            break;
        end
    end
end
end
function [Hyperlist_new,Hypermean_new,HyperX_new,HyperSupport_new,NH_new]=HyperCube_assign(Index,data,Hyperlist,Hypermean,HyperX,HyperSupport,NH,k)
if k==1
    Hyperlist_new=Index;
    Hypermean_new=data;
    HyperX_new=data.^2;
    HyperSupport_new=1;
    NH_new=1;
else
    ID=strmatch(Index,Hyperlist);
    if length(ID)==0
        Hyperlist_new=[Hyperlist;Index];
        Hypermean_new=[Hypermean;data];
        HyperX_new=[HyperX;data.^2];
        HyperSupport_new=[HyperSupport;1];
        NH_new=NH+1;
    else
        Hyperlist_new=Hyperlist;
        NH_new=NH;
        Hypermean_new=Hypermean;
        HyperX_new=HyperX;
        HyperSupport_new=HyperSupport;
        HyperSupport_new(ID)=HyperSupport(ID)+1;
        Hypermean_new(ID,:)=Hypermean(ID,:).*HyperSupport(ID)/HyperSupport_new(ID)+data./HyperSupport_new(ID);
        HyperX_new(ID,:)=HyperSupport(ID)/HyperSupport_new(ID)*HyperX(ID,:)+data.^2/HyperSupport_new(ID);
    end
end
end
function [Hyper_MMtypicality]=HyperCube_MMtypicality(Hypermean,HyperSupport,NH,mean_global,X_global,Distancetype)
SUMPI=sum(X_global)-sum(mean_global.^2);
Density=zeros(NH,1);
for j=1:1:NH
    Density(j)=SUMPI/(sum((Hypermean(j,:)-mean_global).^2)+SUMPI);
end
Hyper_MMtypicality=Density.*HyperSupport./sum(Density.*HyperSupport);
end
function [ModeNumber,Center,CenterIndex]=Hypercube_centre_detection2(HyperMMtypicality,CenterMatrix,Hyperlist,NH,N,W)
Center=[];
ModeNumber=0;
CenterIndex=[];
for j=1:1:NH
    SQ=Hyperlist(j,:);
    MQ=zeros(W,3);
    NQ=zeros(W,1);
    for i=1:1:W
        if SQ(i)>1&&SQ(i)<N
            MQ(i,:)=[(SQ(i)-1):1:(SQ(i)+1)];
            NQ(i)=3;
        end
        if SQ(i)==1
            MQ(i,:)=[SQ(i),SQ(i)+1,0];
            NQ(i)=2;
        end
        if SQ(i)==N
            MQ(i,:)=[SQ(i)-1,SQ(i),0];
            NQ(i)=2;
        end
    end
    Ll=1;
    for i=1:1:W
        Ll=Ll*NQ(i);
    end
    List=zeros(Ll,W);
    LL=Ll;
    ll=1;
    for i=1:1:W
        LL=LL/NQ(i);
        for v=1:1:ll
            for c=1:1:NQ(i)
                for k=1:1:LL
                    List(LL*NQ(i)*(v-1)+LL*(c-1)+k,i)=MQ(i,c);
                end
            end
        end
        ll=ll*NQ(i);
    end
    IMM=[];
    %     CO=0;
    for i=1:1:Ll
        a=[];
        a=strmatch(List(i,:),Hyperlist);
        if length(a)==1
            IMM=[IMM;HyperMMtypicality(a)];
        end
    end
    if max(IMM)==HyperMMtypicality(j)
        ModeNumber=ModeNumber+1;
        Center=[Center;CenterMatrix(j,:)];
        CenterIndex=[CenterIndex;j];
    end
end
end
function [Mode_mean,Mode_X2,Mode_support]=HyperCube_datacloud_parameters_calculator(ModeNumber,Center,Hypermean,HyperX,HyperSupport,NH,W,Distancetype)
Label=zeros(NH,1);
for i=1:1:NH
    distance=zeros(ModeNumber,1);
    for k=1:1:ModeNumber
        distance(k)=pdist([Center(k,:);Hypermean(i,:)],Distancetype);
    end
    [Value,Label(i)]=min(distance);
end
Mode_support=zeros(ModeNumber,1);
Mode_X=zeros(ModeNumber,W);
Mode_X2=zeros(ModeNumber,1);
Mode_mean=zeros(ModeNumber,W);
for ii=1:1:ModeNumber
    seq=find(Label==ii);
    l=length(seq);
    Mode_support(ii)=sum(HyperSupport(seq));
    for i=1:1:l
        Mode_X(ii,:)=Mode_X(ii,:)+HyperSupport(seq(i))/Mode_support(ii)*HyperX(seq(i),:);
        Mode_mean(ii,:)=Mode_mean(ii,:)+HyperSupport(seq(i))/Mode_support(ii)*Hypermean(seq(i),:);
    end
    Mode_X2(ii)=sum(Mode_X(ii,:));
end
end
function [IDX,C]=HyperCube_offline(data,Granularity)
W=length(data(1,:));
Distancetype='euclidean';
[Density,Uniquesample,~]=Density_Calculator(data,Distancetype);
[M,Uniquesample,maxvalue,minvalue]=data_normalization(Uniquesample);
[HyperMMtypicality,~,CenterMatrix,Hyperlist,NH]=HyperCube_Division(Uniquesample,Density,Granularity);
[ModeNumber,Center,~]=Hypercube_centre_detection(HyperMMtypicality,CenterMatrix,Hyperlist,NH,Granularity,W);
[Centers]=data_denormalization(Center,maxvalue,minvalue);
[~,Membernumber,~]=cloud_member_recruitment(ModeNumber,Centers,data,Distancetype);
[~,C]=small_clouds_filters1(Centers,Membernumber);
[~,~,IDX,~,~]=forming_data_cloud(C,data);
end
function [Density,Uniquesample,Frequency]=Density_Calculator(data,model)
[L,W]=size(data);
Uniquesample=data;
Frequency=ones(L,1);
aver=mean(data);
X=sum(sum(data.^2))/L;
Density=zeros(L,1);
Delta=X-sum(aver.^2);
for i=1:1:L
    Density(i)=Delta/(sum((aver-data(i,:)).^2)+Delta);
end
end
function [M,data_new,maxvalue,minvalue]=data_normalization(data)
L=length(data(1,:));
W=length(data(:,1));
maxvalue=zeros(L,1);
minvalue=zeros(L,1);
% M=sqrt(2);% DA_1
M=1;
data_new=zeros(W,L);
for i=1:1:L
    maxvalue(i)=max(data(:,i));
    minvalue(i)=min(data(:,i));
    data_new(:,i)=(data(:,i)-minvalue(i))/(maxvalue(i)-minvalue(i));
end
end
function [HyperMMtypicality,supportMatrix,CenterMatrix,Hyperlsit,NH]=HyperCube_Division(Uniquesample,MMtypicality,N)
[L,W]=size(Uniquesample);
HyperMMtypicality=[];
supportMatrix=[];
CenterMatrix=[];
NH=0;
interval=1/N;
for i=1:1:L
    a=zeros(1,W);
    for j=1:1:W
        for k=1:1:N
            if Uniquesample(i,j)>=(N)*interval
                a(j)=N;
                break;
            end
            if Uniquesample(i,j)>=(k-1)*interval&&Uniquesample(i,j)<(k)*interval
                a(j)=k;
                break;
            end
        end
    end
    seq=find(a==0);
    if NH==0
        Hyperlsit=a;
        NH=NH+1;
        CenterMatrix=Uniquesample(i,:);
        HyperMMtypicality=MMtypicality(i);
        supportMatrix=1;
    else
        count=0;
        for v=1:1:NH
            if Hyperlsit(v,:)==a
                count=count+1;
                HyperMMtypicality(v)=HyperMMtypicality(v)+MMtypicality(i);
                supportMatrix(v)=supportMatrix(v)+1;
                CenterMatrix(v,:)=(supportMatrix(v)-1)/supportMatrix(v)*CenterMatrix(v,:)+1/supportMatrix(v)*Uniquesample(i,:);
                break
            end
        end
        if count==0
            Hyperlsit=[Hyperlsit;a];
            HyperMMtypicality=[HyperMMtypicality;MMtypicality(i)];
            supportMatrix=[supportMatrix;1];
            CenterMatrix=[CenterMatrix;Uniquesample(i,:)];
            NH=NH+1;
        end
    end
end
end
function [ModeNumber,Center,CenterIndex]=Hypercube_centre_detection(HyperMMtypicality,CenterMatrix,Hyperlist,NH,N,W)
Center=[];
ModeNumber=0;
CenterIndex=[];
for j=1:1:NH
    SQ=Hyperlist(j,:);
    MQ=zeros(W,3);
    NQ=zeros(W,1);
    for i=1:1:W
        if SQ(i)>1&&SQ(i)<N
            MQ(i,:)=[(SQ(i)-1):1:(SQ(i)+1)];
            NQ(i)=3;
        end
        if SQ(i)==1
            MQ(i,:)=[SQ(i),SQ(i)+1,0];
            NQ(i)=2;
        end
        if SQ(i)==N
            MQ(i,:)=[SQ(i)-1,SQ(i),0];
            NQ(i)=2;
        end
    end
    Ll=1;
    for i=1:1:W
        Ll=Ll*NQ(i);
    end
    List=zeros(Ll,W);
    LL=Ll;
    ll=1;
    for i=1:1:W
        LL=LL/NQ(i);
        for v=1:1:ll
            for c=1:1:NQ(i)
                for k=1:1:LL
                    List(LL*NQ(i)*(v-1)+LL*(c-1)+k,i)=MQ(i,c);
                end
            end
        end
        ll=ll*NQ(i);
    end
    IMM=[];
    for i=1:1:Ll
        a=strmatch(List(i,:),Hyperlist);
        if length(a)==1
            IMM=[IMM;HyperMMtypicality(a)];
        end
    end
    if max(IMM)==HyperMMtypicality(j)
        ModeNumber=ModeNumber+1;
        Center=[Center;CenterMatrix(j,:)];
        CenterIndex=[CenterIndex;j];
    end
end
end
function [data]=data_denormalization(data,maxvalue,minvalue)
[L,W]=size(data);
data1=zeros(L,W);
for i=1:1:L
    for j=1:1:W
        data1(i,j)=data(i,j)*(maxvalue(j)-minvalue(j))+minvalue(j);
    end
end
data=data1;
end
function [Members,Membernumber,Membership]=cloud_member_recruitment(ModelNumber,Center_samples,Uniquesample,Distancetype)
[L,W]=size(Uniquesample);
Membership=zeros(L,ModelNumber);
Members=zeros(L,ModelNumber*W);
Count=zeros(1,ModelNumber);
for j=1:1:L
    distance3=zeros(1,ModelNumber);
    for i=1:1:ModelNumber
        distance3(i)=pdist([Center_samples(i,:);Uniquesample(j,:)],Distancetype);
    end
    [value,posi]=min(distance3);
    Count(posi)=Count(posi)+1;
    Membership(Count(posi),posi)=j;
    Members(Count(posi),1+W*(posi-1):1:W*posi)=Uniquesample(j,:);
end
Membernumber=Count;
end
function [ModelNumber,center]=small_clouds_filters1(Mode_mean,Mode_support)
threshold=mean(Mode_support)-2*std(Mode_support);
seq=find(Mode_support>threshold);
ModelNumber=length(seq);
center=Mode_mean(seq,:);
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
