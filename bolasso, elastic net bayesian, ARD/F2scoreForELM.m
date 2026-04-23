function [lineF,index]= F2scoreForELM(ASample,BSample)
%ASample代表A类的样本（即说谎者的样本，并且已经带了导师），BSample代表B类的样本（即非说谎者的样本，并且已经带了导师）,并且带导师，本函数主要是用来寻找最优特征.
%中间调用了[AverageTrainingAccuracy,AverageTestingAccuracy]=myELMbaoliforEEG(A,B,10,i);函数以及CalculateTestAccuracy函数
[A_m,A_n]=size(ASample);%求出A类的行列
[B_m,B_n]=size(BSample);%求出B类的行列
A=ASample;%保留原样本
B=BSample;%保留原样本
X=(sum(A)+sum(B))/(A_m+B_m);
X=X(:,1:end-1);%所有的特征之和，X为行矩阵，各行的值就是它对应特征的总和
XA=sum(A)/A_m;%求平均
XA=XA(:,1:end-1);%A类的所有特征之和，行矩阵，，各行对应的值就是它所对应的特征的总和,并去掉导师
XB=sum(B)/B_m;%求平均
XB=XB(:,1:end-1);%B类的所有特征之和，行矩阵，各行对应的值就是它所对应的特征的总和并去掉导师
X1=0;%定义初值
X2=0;%定义初值
F=[];%定义F的初值


%%%%%%%%%%%%%%%计算F的值
for i=1:A_n-1
   for k=1:A_m
       X1=(ASample(k,i)-XA(i))^2+X1;
   end
   X1=X1/(A_m-1);
   for k=1:B_m
       X2=(BSample(k,i)-XB(i))^2+X2;
   end
   X2=X2/(B_m-1);
   temp_F=((XA(i)-X(i))^2+(XB(i)-X(i))^2)/(X1+X2);
   %fprintf('this is %dth feature,F is %f\n',i,temp_F);
   F=[F,temp_F];
end%至此求出了F值，为下面做分类提供条件
[lineF,index]=sort(F,'descend');%将F排序lineF为排序后的矩阵，index为它在原矩阵里面的索引
% A=ASample(:,end);%取出导师，因为每一个特征都需要跟导师合并后才能送入训练
% B=BSample(:,end);%取出导师，因为每一个特征都需要跟导师合并后才能送入训练
% %  AllTrainingAccuracy=[];%赋给所有训练精确度初值，为了方便作图
% %  AllTestingAccuracy=[];%赋给所有训练精确度初值，为了方便作图
% maxAccuracy=0;%定义最大的准确率，为了找出最好的特征维数
% % sensitiveAccuracyAll=ones(15,15);%所有的敏感度准确率
% % specifyAccuracyAll=ones(15,15);%所有的特异度准确率
% Start_Time=cputime;
%  for s=1:30%不断地按照顺序加入特征的个数并计算各准确率，index为行向量
%      A=[ASample(:,index(s)),A];%不断地按照排序将数据与导师合并后送入训练，每次按照排序增加一个特征
%      B=[BSample(:,index(s)),B]; %不断地按照排序将数据与导师合并后送入训练，每次按照排序增加一个特征
% %      fprintf('所取特征为：');
% %      for k=1:s
% %         fprintf('%dth,',index(k));%输出所取的特征所在列数  
% %      end
% 
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%调用暴力测试函数，寻找最佳参数和最佳特征维数，最佳节点等参数
%      [flagt,TheAveragesensitiveAccuracy,TheAveragespecifyAccuracy,tempmaxAccuracy,finaInputWeight,finalOutputWeight,finalBiasofHiddenNeurons,TestSet]=myELMbaoliforEEG(A,B,15,s);%调用函数求准确率
% %      sensitiveAccuracyForNHNFor11Feature=TempTheAveragesensitiveAccuracy;
% %      specifyAccuracyForNHNFor11Feature=TempTheAveragespecifyAccuracy;
% %      save sensitiveAccuracyForNHNFor11Feature.mat sensitiveAccuracyForNHNFor11Feature
% %      save specifyAccuracyForNHNFor11Feature.mat specifyAccuracyForNHNFor11Feature
%      AlltempmaxAccuracy(s)=tempmaxAccuracy;%所有的不同特征维数下的最佳节点下的平均准确率
%      sensitiveAccuracyAll(s,:)=TheAveragesensitiveAccuracy;%保存所有的最佳节点下的十五次敏感度准确率
%      specifyAccuracyAll(s,:)=TheAveragespecifyAccuracy;%保存所有的最佳节点下的十五次特异度准确率
%      fprintf('对于此种特征下tempmaxAccuracy is %f,最佳节点是：%d\n',tempmaxAccuracy,flagt);
%      if tempmaxAccuracy>maxAccuracy%作比较以期待找到最佳特征维数
%          maxAccuracy=tempmaxAccuracy;%保留最佳特征维数下的平均准确率
%          BestI=s;%保留最佳准确率时所取的特征维数
%          Theflag(s)=flagt;%将所有不同特征维数的情况下的最佳节点全部保存下来，方便作图
%          BestT=flagt;%保留最佳特征维数下的最佳节点数
%          InputWeightforTheBestNodeAndfeature=finaInputWeight;%保留最佳节点下，十个子训练集下的最后一次所得到的输入权值（由于其中取了随机，所以必须传出来）  
%          OutputWeightforTheBestNodeAndfeature=finalOutputWeight;%保留最佳节点下，十个子训练集下的最后一次所得到的输出权值（由于其中取了随机，所以必须传出来）
%          maxartiWithTea=TestSet;%保留最佳节点下，十五个测试集
%          BiasofHiddenNeuronsforTheBestNodeAndfeature=finalBiasofHiddenNeurons;%保留最佳节点下，十五个测试集十个子训练集下的最后一次所得到的bias（由于其中取了随机，所以必须传出来）
% %          FinaltrainingTime=TrainingTime;
%      end
%  end%end for s,作为30维特征循环的结束，自此我们得到了最佳的参数.
% %  
% % save InputWeightforTheBestNodeAndfeature.mat InputWeightforTheBestNodeAndfeature
% % save maxartiWithTea.mat maxartiWithTea
% % save OutputWeightforTheBestNodeAndfeature.mat OutputWeightforTheBestNodeAndfeature
% % save BiasofHiddenNeuronsforTheBestNodeAndfeature.mat BiasofHiddenNeuronsforTheBestNodeAndfeature
% % End_Time=cputime;
% % Training_Time=End_Time-Start_Time;
% % save Training_Time.mat Training_Time
% %  save AllsensitiveAccuracy.mat sensitiveAccuracyAll%所有的敏感度准确率，31*15的矩阵
% %  save AllspecifyAccuracy.mat specifyAccuracyAll%所有的特异度准确率，31*15的矩阵
% %  save tempmaxAccuracyAll.mat AlltempmaxAccuracy%每一个最佳节点下的所有，全部平均准确率
% %  save Theflag.mat Theflag%每一维特征下的最佳节点
% %  fprintf('取得最佳值时候，平均准确率为 is %f,特征为 is %d,节点为:%d,训练时间为：%f\n',maxAccuracy,BestI,BestT,Training_Time);
% % 
% % %  
% %  figure(1)%做节点图
% %  plot(Theflag,'r-o')
% %  figure(2)%做敏感度图
% %  plot(sensitiveAccuracyAll(BestI,:))
% %   figure(3)%做特异度图
% %   plot(specifyAccuracyAll(BestI,:))
% %   figure(4)%做不同特征维数下，最佳节点下的总的平均准确率图
% %   plot(AlltempmaxAccuracy)
% 
% %%%%%%%%%%%%%%%在得到最佳参数以后，计算此时的准确率.
% [Testsensitiveaccuracy,Testspecifyaccuracy]=CalculateTestAccuracyNew2(maxartiWithTea,InputWeightforTheBestNodeAndfeature,OutputWeightforTheBestNodeAndfeature,BiasofHiddenNeuronsforTheBestNodeAndfeature);%此处返回的最佳值下的敏感度准确率和特异度准确率
% % fprintf('当找到最好维数的测试灵敏度准确率：%f，特异度准确率：%f\n',Testsensitiveaccuracy,Testspecifyaccuracy);
% % %  X1=1:size(AllTrainingAccuracy,2);%作图
% %  plot(X1,AllTrainingAccuracy,'r-o');
% %  figure(2)
% %  X2=1:size(AllTestingAccuracy,2);
% %  plot(X2,AllTestingAccuracy,'r-o');
end
