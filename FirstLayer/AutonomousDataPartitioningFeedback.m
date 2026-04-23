%% Copyright (c) 2018, Plamen P. Angelov and Xiaowei Gu

%% All rights reserved. Please read the "license.txt" for license terms.

%% This code is the Autonomous Data Partitioning Algorithm described in:
%==========================================================================================================
%% X. Gu, P. Angelov and J. Principe, A Method for Autonomous Data Partitioning, 
%% Information Sciences, 2018, DOI:10.1016/j.ins.2018.05.030.
%==========================================================================================================
%% Please cite the paper above if this code helps.

%% For any queries about the code, please contact Prof. Plamen P. Angelov and Mr. Xiaowei Gu 
%% {p.angelov,x.gu3}@lancaster.ac.uk

%% Programmed by Xiaowei Gu
function [Output]=AutonomousDataPartitioning(Input,Mode, matrixCC)
%%%%%%%%%%%%%%%%%%
%%  Mode
%%  'Offline'  - Executes the offline ADP algorithm with the static data.

%%  'Evolving' - Executes the evolving ADP algorithm with the streaming data from the scratch. In this mode, the algorithm learns from the data on a sample-by-sample basis.

%%  'Updating' - Updates the trained model using the evolving ADP algorithm with the newly observed data on a sample-by-sample basis, and later performs data partitioning on all data.

%%%%%%%%%%%%%%%%%%
%% Input
%% 'Offline' Mode  - 1) Input.StaticData    
%The observed data matrix; each row is a data sample.

%% 'Evolving' Mode - 1) Input.StreamingData
%The observed data matrix; each row is a data sample.

%% 'Updating' Mode - 1)Input.NewData    
%The observed data matrix; each row is a data sample.
%%                   2)Input.HistoricalData 
%The data matrix consisting of all the previously processed data; each row is a data sample; this is for producing ultimate data partitioning.
%%                   3)Input.SystemParams   
%The trained model.
%%%%%%%%%%%%%%%%%%
%% Output
%%    Output.C             - Centers/prototypes of the identified data clouds; each row is a center/prototype.
%%    Output.IDX           - Data cloud indices of data the samples; each row is the index of the data sample in the same row in the  input data matrix
%%    Output.SystemParams  - Structure and meta-parameters of the model identified through the learning process, with which the model can continue self-evolving and self-updating without a full retraining when new data samples are observed. 

if strcmp(Mode,'Offline')==1
    data=Input.StaticData;
    [center, sigma]=OfflineVersion(data);
    [Param.ModelNumber,C,IDX,Param.Support, matrixCC]=FormingDataCloud(center,data, matrixCC, Input.labels, Input.opcao);
    Param.Center=C;
    Param.sig=sigma;
    Param.Global_X=mean(sum(data.^2,2),1);
    Param.Global_mean=mean(data,1);
    Param.K=size(data,1);
end
if strcmp(Mode,'Evolving')==1
    data=Input.StreamingData;
    [ModelNumber,center,Support,Global_mean,Global_X,L, sig]=EvolvingVersion(data, Input.labels);
    Param.ModelNumber=ModelNumber;
    Param.Center=center;
    Param.Support=Support;
    Param.sig=sig;
    Param.Global_X=Global_X;
    Param.Global_mean=Global_mean;
    Param.K=L;
    [~,C,IDX,~, matrixCC]=FormingDataCloud(center,data, matrixCC);
    [~,center]=RemoveAbnormalDataClouds(ModelNumber,center,Support);
    
end
if strcmp(Mode,'Updating')==1
    data=Input.NewData;
    data2=Input.HistoricalData;
    Param=Input.SystemParams;
    ModelNumber=Param.ModelNumber;
    center=Param.Center;
    Support=Param.Support;
    Global_X=Param.Global_X;
    Global_mean=Param.Global_mean;
    K=Param.K;
    sigma=Param.sig;
    clear Param
    [ModelNumber,center,Support,Global_mean,Global_X,L,sig,matrixCC]=HybridVersion(data,Global_mean,Global_X,ModelNumber,center,Support,K, sigma, matrixCC, Input.labels, Input.opcao);
    Param.ModelNumber=ModelNumber;
    Param.Center=center;
    Param.Support=Support;
    Param.Global_X=Global_X;
    Param.Global_mean=Global_mean;
    Param.K=L;
    Param.sig=sig;
    [~,center]=RemoveAbnormalDataClouds(ModelNumber,center,Support);
    [~,C,IDX,~, matrixCC]=FormingDataCloud(center,[data;data2], matrixCC);
end
Output.C=C;
Output.IDX=IDX;
Output.SIGMA=Param.sig;
Output.SystemParams=Param;
Output.matrixCC=matrixCC;
end
function [ModelNumber,center,Support,Global_mean,Global_X,L, sig]=EvolvingVersion(data, labels)
[L,W]=size(data);
Global_mean=mean(data(1,:),1);
Global_X=sum(data(1,:).^2);
center=data(1,:);
Support=[1];
sig=[];
ModelNumber=1;
for ii=2:1:L
    Global_mean=(ii-1)/ii*Global_mean+data(ii,:)/ii;
    Global_X=(ii-1)/ii*Global_X+sum(data(ii,:).^2)/ii;
    dist=pdist2([data(ii,:);center],Global_mean,'chebychev');
    VC=sqrt(2*(Global_X-sum(Global_mean.^2)));
    SIGMA=VC/2;
    if min(dist(2:1:ModelNumber+1))>dist(1)||max(dist(2:1:ModelNumber+1))<dist(1)
        ModelNumber=ModelNumber+1;
        Support=[Support;1];
        center=[center;data(ii,:)];
        sig=[sig;SIGMA];
    else
        dist2=pdist2(data(ii,:),center, 'chebychev');
        [V,pos]=min(dist2);
        %         V=V^2;
        if V<SIGMA%||V<(Local_X(pos)-sum(center(pos,:).^2))
            center(pos,:)=center(pos,:)*Support(pos)/(Support(pos)+1)+data(ii,:)/(Support(pos)+1);
            Support(pos)=Support(pos)+1;
            sig=[sig;SIGMA];
        else
            ModelNumber=ModelNumber+1;
            Support=[Support;1];
            center=[center;data(ii,:)];
            sig=[sig;SIGMA];
        end
    end
end
end
function [ModelNumber,center]=RemoveAbnormalDataClouds(ModelNumber,center,Support)
seq0=find(Support==1);
M0=length(seq0);
ModelNumber=ModelNumber-M0;
C0=center(seq0,:);
seq0=find(Support>1);
center=center(seq0,:);
Support=Support(seq0);
dist0=pdist2(C0,center,'chebychev');
[~,id]=min(dist0,[],2);
for i=1:1:M0
    if (prod(size(id))~=0)
        Support(id(i))=Support(id(i))+1;
        center(id(i),:)=center(id(i),:).*Support(id(i))./(Support(id(i))+1)+C0(i,:)./(Support(id(i))+1);
    end
end

end
function [UD2, SIG2]=OfflineVersion(data)
[L,W]=size(data);
[UD,J,K]=unique(data,'rows');
F = histc(K,1:numel(J));
LU=length(UD(:,1));
%%
dist=pdist(UD,'chebychev');
dist=squareform(dist).^2;
unidata_pi=sum(dist.*repmat(F',LU,1),2);
unidata_density=unidata_pi'*F./(unidata_pi.*2*L);
unidata_glodensity=unidata_density.*F;
[~,pos]=max(unidata_glodensity);
seq=1:1:LU;
seq=seq(seq~=pos);
Rank=zeros(LU,1);
Rank(1,:)=pos;
for i=2:1:LU
    [~,pos0]=min(dist(pos,seq));
    pos=seq(pos0);
    Rank(i,:)=pos;
    seq=seq(seq~=pos);
end
UD1=UD(Rank,:);
UGDen=unidata_glodensity(Rank);
F1=F(Rank);
Gradient=zeros(2,LU-2);
Gradient(1,:)=UGDen(1:1:LU-2)-UGDen(2:1:LU-1);
Gradient(2,:)=UGDen(2:1:LU-1)-UGDen(3:1:LU);
seq2=2:1:LU-1;
seq1=find(Gradient(1,:)<0&Gradient(2,:)>0);
if Gradient(2,LU-2)<0
    seq3=[1,seq2(seq1),LU];
else
    seq3=[1,seq2(seq1)];
end
LU2=length(seq3);
UD2=UD1(seq3,:);
dist1=pdist2(UD2,data);
[~,seq4]=min(dist1,[],1);
centre=zeros(LU2,W);
Mnumber=zeros(LU2,1);
for i=1:1:LU2
    seq5=find(seq4==i);
    Mnumber(i)=length(seq5);
    centre(i,:)=mean(data(seq5,:));
end
seq0=find(Mnumber==1);
M0=length(seq0);
LU2=LU2-M0;
C0=centre(seq0,:);
seq0=find(Mnumber>1);
centre=centre(seq0,:);
Mnumber=Mnumber(seq0);
dist0=pdist2(C0,centre,'chebychev');
[~,id]=min(dist0,[],2);
for i=1:1:M0
    centre(id(i),:)=centre(id(i),:).*Mnumber(id(i))./(Mnumber(id(i))+1)+C0(i,:)./(Mnumber(id(i))+1);
    Mnumber(id(i))=Mnumber(id(i))+1;
end
UD2=centre;
LU3=0;
COUNT=0;
while LU2~=LU3&&LU2>2
    COUNT=COUNT+1;
    LU3=LU2;
    dist1=pdist2(UD2,data);
    [~,seq4]=min(dist1,[],1);
    centre=zeros(LU2,W);
    Mnumber=zeros(LU2,1);
    sigma=zeros(LU2,1);
    seq7=[];
    for i=1:1:LU2
        seq5=find(seq4==i);
        if length(seq5)>=2
            Mnumber(i)=length(seq5);
            centre(i,:)=mean(data(seq5,:));
            sigma(i)=sqrt(sum(sum(data(seq5,:).^2))/Mnumber(i)-sum(centre(i,:).^2));
            if sigma(i)==0
                seq7=[seq7;i];
            end
        else
            seq7=[seq7;i];
        end
    end
    Mnumber(seq7)=[];
    centre(seq7,:)=[];
    sigma(seq7)=[];
    LU2=LU2-length(seq7);
    dist1=pdist(centre,'chebychev');
    dist3=squareform(dist1);
    cen_pi=sum(dist3.^2.*repmat(Mnumber',LU2,1),2);
    cen_gdensity=cen_pi'*Mnumber./(cen_pi.*2*LU2).*Mnumber;
    seq3=[];
    SIGMA=mean(dist1(find(dist1<=mean(dist1(find(dist1<=mean(dist1)))))))/2;
    dista=dist3-ones(LU2)*SIGMA;
    for i=1:1:LU2
        seq1=[1:1:i-1,i+1:1:LU2];
        seq=seq1(find(dista(i,seq1)<0));
        if isempty(seq)~=1
            if cen_gdensity(i)>max(cen_gdensity(seq))
                seq3=[seq3;i];
            end
        else
            seq3=[seq3;i];
        end
        
    end
    LU2=length(seq3);
    UD2=centre(seq3,:);
    SIG2=sigma;
end
end
function [C,center,IDX,Support, matrixCC]=FormingDataCloud(centre,data, matrixCC, labels, opcao)
dist=pdist2(data,centre,'chebychev');
W=length(centre(1,:));
[L,C]=size(dist);
[~,IDX]=min(dist,[],2);
if(isempty(matrixCC))
    if strcmp(opcao,'multclass')==1
    ouputmodel=bi2de(labels);
    else
        ouputmodel=labels;
    end
[D, E]=size(unique(ouputmodel));
   G=confusionmat(ouputmodel, IDX);
   matrixCC=G(1:D,1:C);
end
Support=zeros(C,1);
IDX0=zeros(L,C);
center=zeros(C,W);
for i=1:1:C
    seq=find(IDX==i);
    Support(i)=length(seq);
    center(i,:)=mean(data(seq,:),1);
end
end
function [ModelNumber,center,Support,Global_mean,Global_X,L,sig, matrixCC]=HybridVersion(data,Global_mean,Global_X,ModelNumber,center,Support,K, sig, matrixCC, labels, opcao)
[L,W]=size(data);
L=L+K;
sig=sig;
for ii=K+1:1:L
    Global_mean=(ii-1)/ii*Global_mean+data(ii-K,:)/ii;
    Global_X=(ii-1)/ii*Global_X+sum(data(ii-K,:).^2)/ii;
    dist=pdist2([data(ii-K,:);center],Global_mean,'chebychev');
    VC=sqrt(2*(Global_X-sum(Global_mean.^2)));
    SIGMA=VC/2;
    [linhasCC, colunasCC]= size(matrixCC);
    if min(dist(2:1:ModelNumber+1))>dist(1)||max(dist(2:1:ModelNumber+1))<dist(1)
        ModelNumber=ModelNumber+1;
        [V,pos]=min(dist);
        if(pos<=colunasCC)
        [clusterClass, outputClass]=max(matrixCC(:, pos));
        if(outputClass>linhasCC)
        matrixCC=[matrixCC;zeros(1,colunasCC)];
        [linhasCC, colunasCC]= size(matrixCC);
        end
        matrixCC=[matrixCC, zeros(linhasCC,1)];
        matrixCC(outputClass,pos)=matrixCC(outputClass,pos)+1;
        end
        Support=[Support;1];
        center=[center;data(ii-K,:)];
        sig=[sig;SIGMA];
        
    else
        dist2=pdist2(data(ii-K,:),center, 'chebychev');
        [V,pos]=min(dist2);
        if strcmp(opcao,'multclass')==1
        lab=bi2de(labels);
        else
            labels(labels==0,:) = 2;
            labels(labels==-1,:) = 2;
        lab=labels;
        end
        if(colunasCC<pos)
            dif=pos-colunasCC;
         matrixCC=[matrixCC, zeros(linhasCC,dif)];
        end
         %[clusterClass, outputClass]=max(matrixCC(:, pos));
         %[linhaLab, colunaLab]=size(lab);
        if (V<SIGMA) %&& (outputClass == lab)
            center(pos,:)=center(pos,:)*Support(pos)/(Support(pos)+1)+data(ii-K,:)/(Support(pos)+1);
            Support(pos)=Support(pos)+1;
            sig=[sig;SIGMA];
             if(outputClass>linhasCC)
        matrixCC=[matrixCC;zeros(1,colunasCC)];
        [linhasCC, colunasCC]= size(matrixCC);
             end
             matrixCC(outputClass,pos)=matrixCC(outputClass,pos)+1;
        else % work here
            if(colunasCC < pos)
                total=sum(matrixCC(:, pos));
                if(total>0)
                    if(clusterClass/total > 0.8)
                        ModelNumber=ModelNumber+1;
                        Support=[Support;1];
                        center=[center;data(ii-K,:)];
                        sig=[sig;SIGMA];
                        if(lab>linhasCC)
                            matrixCC=[matrixCC;zeros(1,colunasCC)];
                            [linhasCC, colunasCC]= size(matrixCC);
                        end
                        matrixCC=[matrixCC, zeros(linhasCC,1)];
                        matrixCC(lab,pos)=matrixCC(lab,pos)+1;
                        
                    end
                end
            end
        end
    end
end
end