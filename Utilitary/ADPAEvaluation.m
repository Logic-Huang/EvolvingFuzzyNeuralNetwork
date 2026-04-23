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
function [evaluation]=ADPAEvaluation(Input,Mode)
%%%%%%%%%%%%%%%%%%
%%  Mode

%%  'Updating' - Updates the trained model using the evolving ADP algorithm with the newly observed data on a sample-by-sample basis, and later performs data partitioning on all data.

%%%%%%%%%%%%%%%%%%
%% Input

%% 'Updating' Mode - 1)Input.NewData    
%The observed data matrix; each row is a data sample.
%%                   2)Input.HistoricalData 
%The data matrix consisting of all the previously processed data; each row is a data sample; this is for producing ultimate data partitioning.
%%                   3)Input.SystemParams   
%The trained model.
%%%%%%%%%%%%%%%%%%
%% Output
%%    evaluation             - Assess whether or not there is a need to update the model.




if strcmp(Mode,'Updating')==1
    data=Input.NewData;
    data2=Input.HistoricalData;
    Param=Input.SystemParams;
    ModelNumber=Param.ModelNumber;
    center=Param.Center;
    oldCenter=center;
    Support=Param.Support;
    Global_X=Param.Global_X;
    Global_mean=Param.Global_mean;
    K=Param.K;
    sigma=Param.sig;
    clear Param
    [ModelNumber,center,Support,Global_mean,Global_X,L,sig]=HybridVersion(data,Global_mean,Global_X,ModelNumber,center,Support,K, sigma);
    Param.ModelNumber=ModelNumber;
    Param.Center=center;
    Param.Support=Support;
    Param.Global_X=Global_X;
    Param.Global_mean=Global_mean;
    Param.K=L;
    Param.sig=sig;
    [~,C,IDX,~, sig]=FormingDataCloud(center,[data;data2], sig);
end
in=IDX(1);

[a, b]=size (C);
[c, d]=size (oldCenter);
if(a==c)
if(sum(oldCenter(in,:)-C(in,:))>0)
    if(abs(sigma(in)-sig(in))>0)
   evaluation=true;
    else
      evaluation=false;  
    end
else
    evaluation=false;
end
else
    evaluation=true;
end
end

function [C,center,IDX,Support, sigma]=FormingDataCloud(centre,data, sigma)
dist=pdist2(data,centre,'chebychev');
W=length(centre(1,:));
[L,C]=size(dist);
[~,IDX]=min(dist,[],2);
Support=zeros(C,1);
IDX0=zeros(L,C);
center=zeros(C,W);
for i=1:1:C
    seq=find(IDX==i);
    Support(i)=length(seq);
    center(i,:)=mean(data(seq,:),1);
    %sigma(i)=sqrt(sum(sum(data(seq,:).^2))/Support(i)-sum(centre(i,:).^2))
end
end
function [ModelNumber,center,Support,Global_mean,Global_X,L,sig]=HybridVersion(data,Global_mean,Global_X,ModelNumber,center,Support,K, sig)
[L,W]=size(data);
L=L+K;
sig=sig;
for ii=K+1:1:L
    Global_mean=(ii-1)/ii*Global_mean+data(ii-K,:)/ii;
    Global_X=(ii-1)/ii*Global_X+sum(data(ii-K,:).^2)/ii;
    dist=pdist2([data(ii-K,:);center],Global_mean,'chebychev');
    VC=sqrt(2*(Global_X-sum(Global_mean.^2)));
    SIGMA=VC/2;
    if min(dist(2:1:ModelNumber+1))>dist(1)||max(dist(2:1:ModelNumber+1))<dist(1)
        ModelNumber=ModelNumber+1;
        [V,pos]=min(dist);
        Support=[Support;1];
        center=[center;data(ii-K,:)];
        sig=[sig;SIGMA];
        
    else
        dist2=pdist2(data(ii-K,:),center, 'chebychev');
        [V,pos]=min(dist2);
        if (V<SIGMA)
            center(pos,:)=center(pos,:)*Support(pos)/(Support(pos)+1)+data(ii-K,:)/(Support(pos)+1);
            Support(pos)=Support(pos)+1;
            sig(pos)=SIGMA;
        else % work here
                        ModelNumber=ModelNumber+1;
                        Support=[Support;1];
                        center=[center;data(ii-K,:)];
                        sig=[sig;SIGMA];
            end
    end
end
end