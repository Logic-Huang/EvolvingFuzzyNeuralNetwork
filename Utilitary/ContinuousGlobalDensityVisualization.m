%% Copyright (c) 2019, Xiaowei Gu and Plamen P. Angelov 
%% All rights reserved. Please read the "license.txt" for license terms.
%% This code visualize the continous global density of data within a given range and resolution defined by user. 
%% This work is described in:
%==========================================================================================================
%% Angelov, P. P., Gu, X., & Príncipe, J. C. (2017). 
%% A generalized methodology for data analysis. 
%% IEEE transactions on cybernetics, vol.48, no.10, 2981-2993.
%==========================================================================================================
%% Please cite the paper above if this code helps.
%% For any queries about the code, please contact Dr. Xiaowei Gu and Prof. Plamen P. Angelov  
%% {x.gu3, p.angelov}@lancaster.ac.uk
%% Programmed by Xiaowei Gu
function ContinuousGlobalDensityVisualization(Data,Resoluation,Attributes,InferenceRange)
%% data           - the data for visualization
%% Resoluation    - the resoluation of the continuous density
%% Attributes     - the the chosen attributes for visualization
%% InferenceRange - the range for visualization
%% Clustering the data and identifying the focal points
[ModelNumber,FocalPoints]=data_partioning_algorithm(Data);
%% Forming Voronoi tessellation around the focal points
[Members,Membernumber,Membership]=cloud_member_recruitment(ModelNumber,FocalPoints,Data,'euclidean');
%% Extracting meta-paramters for continous global density calculation
[~,centers,X,~,Weight]=global_density_Calculator(ModelNumber,Members,Membernumber);
%% Obtaining the continous global density by making interpolation and extrapolation in the data space
[~,Inference_Density,SEQ1,SEQ2]=InferenceMakeing(ModelNumber,centers,X,Weight,InferenceRange,Resoluation,Attributes);
%% Visualization
figure
H=surf(SEQ2,SEQ1,Inference_Density,'edgecolor','none');
set(H, 'edgecolor','none')
ylabel('x_1')
xlabel('x_2')
zlabel('D^{G}(x)')
set(gca, 'FontSize', 12)
view(-58,30)
axis([InferenceRange(2,:),InferenceRange(1,:),0,1])
end
function [LU2,UD2]=data_partioning_algorithm(data)
[L,W]=size(data);
[UD,J,K]=unique(data,'rows');
F = histc(K,1:numel(J));
LU=length(UD(:,1));
%%
dist=pdist(UD,'euclidean');
dist=squareform(dist).^2;
unidata_pi=sum(dist.*repmat(F',LU,1),2);
unidata_density=unidata_pi'*F./(unidata_pi.*2*L);
unidata_glodensity=unidata_density.*F;
unidata_glodensity=unidata_glodensity./sum(unidata_glodensity);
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
%%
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
dist0=pdist2(C0,centre,'euclidean');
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
    dist1=pdist(centre,'euclidean');
    dist3=squareform(dist1);
    cen_pi=sum(dist3.^2.*repmat(Mnumber',LU2,1),2);
    cen_gdensity=cen_pi'*Mnumber./(cen_pi.*2*LU2).*Mnumber;
    seq3=[];
    for i=1:1:LU2
        SIGMA=sigma(i)*2;
        dista=dist3(i,:)-ones(1,LU2)*SIGMA;
        seq1=[1:1:i-1,i+1:1:LU2];
        seq=seq1(find(dista(seq1)<0));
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
end
end
function [Members,Membernumber,Membership]=cloud_member_recruitment(ModelNumber,Center_samples,Uniquesample,Distancetype)
[L,W]=size(Uniquesample);
Membership=zeros(L,ModelNumber);
Members=zeros(L,ModelNumber*W);
Membernumber=zeros(1,ModelNumber);
dist=pdist2(Center_samples,Uniquesample,Distancetype);
[~,seq4]=min(dist,[],1);
for ii=1:1:ModelNumber
    seq5=find(seq4==ii);
    Membernumber(ii)=length(seq5);
    Members(1:1:Membernumber(ii),1+W*(ii-1):1:W*ii)=Uniquesample(seq5,:);
    Membership(1:1:Membernumber(ii),ii)=seq5;
    
end
end
function [Global_Density,centers,X,PI_SUM,Weight]=global_density_Calculator(ModelNumber,Members,Membernumber)
L=length(Members(:,1));
W=length(Members(1,:))/ModelNumber;
centers=zeros(ModelNumber,W);
X=zeros(ModelNumber,W);
for i=1:1:ModelNumber
    centers(i,1:1:W)=mean(Members(1:1:Membernumber(i),(1+(i-1)*W):1:i*W));
    X(i,:)=mean(Members(1:1:Membernumber(i),(1+(i-1)*W):1:i*W).^2,1);
end
PI_SUM=zeros(1,ModelNumber);
for i=1:1:ModelNumber
    if Membernumber(i)>1
    PI_SUM(i)=(sum(X(i,:))-sum(centers(i,1:1:W).^2));
    else
      PI_SUM(i)=1;
    end
end
TotalNumber=Membernumber;
Weight=TotalNumber./(sum(TotalNumber));
Global_Density=zeros(L,ModelNumber);
end
function [Inference_Typicality,Inference_Density,SEQ1,SEQ2]=InferenceMakeing(ModeNumber,Average_Sample,X,Weight,InferenceRange,Inference_Interval,dimension)
damin=zeros(1,2);
damax=zeros(1,2);
for i=1:1:2
    damin(i)=InferenceRange(i,1);
    damax(i)=InferenceRange(i,2);
end
IN=(damax-damin)./Inference_Interval+ones(1,2);
Delta=zeros(ModeNumber,1);
for k=1:1:ModeNumber
    Delta(k)=sum(X(k,dimension))-sum(Average_Sample(k,dimension).^2);
end
SEQ=zeros(IN(1),IN(2));
Inference_Typicality=zeros(IN(1),IN(2));
count=0;
INFER=zeros(IN(1)*IN(2),2);
for i=1:1:IN(1)
    for j=1:1:IN(2)
        count=count+1;
        SEQ(i,j)=count;
        INFER(count,:)=[damin(1)+(i-1)*Inference_Interval,damin(2)+(j-1)*Inference_Interval];
    end
end
Inference_halfty=zeros(IN(1)*IN(2),1);
for k=1:1:ModeNumber
    if Delta(k)~=0
        Inference_halfty=Inference_halfty+Weight(k)*sqrt(Delta(k))./(sum((INFER-repmat(Average_Sample(k,dimension),IN(1)*IN(2),1)).^2,2)+Delta(k)).^1.5;
    else
        Inference_halfty=Inference_halfty+0;
    end
end
Inference_halfty=gamma(1.5)*Inference_halfty./(pi^1.5);
for i=1:1:IN(1)
    for j=1:1:IN(2)
        Inference_Typicality(i,j)=Inference_halfty(SEQ(i,j));
    end
end
Inference_Density=zeros(IN(1),IN(2));
Inference_halfty=zeros(IN(1)*IN(2),1);
for k=1:1:ModeNumber
    if Delta(k)~=0
        Inference_halfty=Inference_halfty+Weight(k)*Delta(k)./(sum((INFER-repmat(Average_Sample(k,dimension),IN(1)*IN(2),1)).^2,2)+Delta(k));
    else
        Inference_halfty=Inference_halfty+0;
    end
end
for i=1:1:IN(1)
    for j=1:1:IN(2)
        Inference_Density(i,j)=Inference_halfty(SEQ(i,j));
    end
end
SEQ1=damin(1):Inference_Interval:damax(1);
SEQ2=damin(2):Inference_Interval:damax(2);
end