%=========================================================================%
% Author:  Paulo Vitor de Campos Souza                                     %
%                                                                         %
% Inicial date:   22/02/2015 - 16:32
% settings: 25/05/2020 - 13:27
%=========================================================================%

%% LIMPA WORKSPACE, LIMPA JANELA DE COMANDOS E FECHA GRÁFICOS
clear
clc
%close all
warning('off','all');
totaltempotreino=0;
totaltreinoteste=0;
totalerrotreino=0;
totalerroteste=0;
totalerrotesteOld=0;
totalsensibility=0;
totalspecificity=0;
erroTesteStream=0;
totalNeuronios=0;
totalauc=0;
totalacuraciaApos=0;
for k=1:1
%% VARIÁVEIS LÓGICAS DO PROBLEMA
normalizarz=false; %só normalizar os neurônios z
regularizar=false; %modelo regularizado pelo bolasso
usarAUC=false;
sampleSelection=false;
plotarDados = false; %plotar as dimensões da base
imprimePertinencia=false;% imprimir pertinencia
graficoDecisao=false; %mostra o espaco de decisao, para datasets de duas dimensões.
plotar3d=false; %plotar o gráfico 3d
imprimeRules=false;% Print all rules
imprimeDensidade=false;
% if(regularizar == false)
% normalizarz=false;    
% end    
if(normalizarz)
    normalizar = false; % normalizar os dados
    else
    normalizar=true;
end
%% %% VARIÁVEIS NUMÉRICAS E LITERAIS DO PROBLEMA    

opcao='classification'; %classification or regression or multclass or series
membershipnames={'m1', 'm2', 'm3', 'm4','m5', 'm6','m7', 'm8', 'm9', 'm10'};% If you choice to print fuzzy rules, define dimensions for the problem. Put then in logical sequence
tipofuncaoPertinencia='gaussmf';% or gaussmf or trimf
primeiracamadaopcao='soda';% or anfis or soda or sodafeedback or Adpa or ddc or bfcm or ibfcm or roc or paralelTeda or sof or ECMAdpa
segundacamadaopcao='bolasso';% bolasso or fscore or ard
tipoNeuronio='2nullunineuron';%or andneuron or orneuron or unineuron or nullneuron or uninullneuron or nullunineuron or 2nullunineuron or 2uninullneuron
treinamento='Updating'; % ou Evolving ou Offline  ou Updating (Soda Adpa)
tipoNeuronioSaida='linear'; %ou linear, sigmoid,sine, tribas, radbas, gauss, raf, relu, elu, leakyrelu, soft-max, ahn
colors = {'b.','c.','r.','g.','y.'};
DistanceType='Cosine';  %  'Mahalanobis', 'Cosine' or 'Euclidean' SOF
GranLevel=2;                % Level of granularity (Once being fixed in offline training stage, it cannot be changed further)- SOF
numeroFuncoesPertinencia=4; %Anfis
tipoPeso= 'single'; %single or leave or rand (You should use leave when there are no missing classes)
gridsize=8; % % The gird size (Soda and bfcm ibfcm)
sigma=0.1; %all
bt = 32;   %bolasso
gamma = 0.7; %bolasso
sparsity=0.9; % ROC
neighbours=10; % ROC
NumberofWorkers=5; %paralelTeda
Chunksize=40; %paralelTeda
InitRad=0.20; %(ddc)
lossAccuracy=3.00;
forgettinfactor=0.1;
label=-1;
percentTrain =0.1;
%% CONFIGURATION

if (strcmp (opcao,'regression')||strcmp (opcao,'series')|| strcmp (opcao,'multclass'))
   usarAUC=false; 
end

if (strcmp (primeiracamadaopcao,'anfis'))
   membershipnames=membershipnames(:,1:numeroFuncoesPertinencia);
end

%% CARREGA DADOS

data = load('heartfailure.csv'); % The database must be configured so that the sort labels are in the last column
%data2=load('Labels_744');
%C= struct2cell(data.Data_Heart);
%data= cell2mat(C');

% If you want to print the fuzzy rules to anfis. put the name of all
% dimensions Put all dimensions in one column
file=fopen('names.names', 'r');
formatSpec = '%s';
nomestext=textscan(file, formatSpec);
countwords=nomestext{1};
[numerlinesNames numbercolumns]=size(countwords);
fclose(file);
% -- Dimension of the data -
[nlin, nCol] = size(data);
X = data(:,1:nCol-1);
Y = data(:,nCol);
unc = unifrnd(0.7,0.8,nlin,1);
%feedback=unc(init);
 %unc=data(:,nCol);
%X = data.RawEEGData;
 %Y = data.Labels;
  maior=max(Y);
 menor=min(Y);
% -- Positive Class: y = 1; Negative Class: y = -1 (Binary Problems)
if (strcmp (opcao,'classification'))
Y(Y==0,:) = label;
Y(Y==2,:) = label;
end

[nLinC, nColC]=size(unique(Y));
if (strcmp (segundacamadaopcao,'ard'))
tipoNeuronioSaida='ahn';
end

%Use a Identity matriz related to the number of outputs
if (strcmp (opcao,'multclass'))
%if(nLinC>3)
Y=Y-1;
 T=unique(Y);
[nLin, nCol] = size(X);
 matrizero=zeros(nLin,nLinC-1);
 Yid=[Y matrizero];
class=eye(nLinC);
for o=1:nLin
    for q=1:nLinC
        if(Yid(o)==T(q,:))
            Yid(o,:)=class(q,:);
        end
    end
end
%Y=Y-menor;
Y=de2bi(Y);
end
if(nCol>3)
graficoDecisao=false; %shows the decision space, for two-dimensional datasets.
plotar3d=false; %plot the 3d graph
end
%% DATA NORMALIZATION
[nLin, nCol] = size(X);
 if(normalizar)
   X = zscore(X);
   % X=X./ sum(X);
 end
 
 if(imprimeDensidade)
MA=max(X,[],1);
MI=min(X,[],1);
INT=MA-MI;
Resoluation=0.5; % define the interval for interpolation and extrapolation. this variable influence the resolution of the visualization
Attributes=[1,2]; % define the two attributes for visualization
InferenceRange=[round(MI(1,Attributes(1))-0.1*INT(1)),round(MA(1,Attributes(1)));round(MI(1,Attributes(2))-0.1*INT(2)),round(MA(1,Attributes(2)))]; % define the range for visualization
ContinuousGlobalDensityVisualization(X,Resoluation,Attributes,InferenceRange)
 end

%[trainInd, valInd, testInd] = dividerand (nLin,0.70,0.0,0.30); % randomiza e divide as amostras conforme os percentuais
 init=round(nLin*percentTrain);
    fin=nLin;
  trainInd= 1:1:init; 
  testInd= init+1:1:fin;
%% DATA SEPARATION
% Randomly picks up indices for training and testing
% - Training Set -
if (strcmp (opcao,'series')) % For time series problem, the model pick up in the sequence
    init=round(nLin*0.7);
    fin=nLin;
  trainInd= 1:1:init; 
  testInd= init+1:1:fin;
end
Xtreinamento = X(trainInd,:);
Ytreinamento = Y(trainInd,:);
unctr=unc(trainInd,:);

% - Test Set -
Xteste = X(testInd,:); 
Yteste = Y(testInd,:);
unct=unc(testInd,:);
Yidt=[];
Yidte=[];
if (strcmp (opcao,'multclass'))
    if(nLinC>3)
       Yidt=Yid(trainInd,:);
       Yidte=Yid(testInd,:);
    end
maior=max((Yteste));
 menor=min((Yteste));
end
%% VIEWING THE DATA
if(plotarDados)
    % - Positive Class Individuals -
Xpos = X(Y==1,:);
[nPos, ~] = size(Xpos);
% - Negative Class Individuals -
Xneg = X(Y==-1,:);
[nNeg, ~] = size(Xneg);
    figure
    plotMatrixImage(dist([Xpos;Xneg]'),'','','Base de Dados ','off')
end
%% FIRST LAYER
start_time_train=cputime;

if(sampleSelection)
    [tam, ~]=size(Xtreinamento);
    test=Xteste(1:tam,:);
    qn=100;
  [q_idx] = validateSamples(Xtreinamento,Ytreinamento, test, qn);
   Xtreinamento(q_idx, :) = []; % remove queried data from the dataset
   Ytreinamento(q_idx, :) = []; % remove queried data from the dataset
end
if (strcmp (primeiracamadaopcao,'anfis'))
[rede, feature_weight_vector1old] = primeiraCamada(Xtreinamento,Ytreinamento, numeroFuncoesPertinencia, imprimePertinencia, tipofuncaoPertinencia, nomestext, numerlinesNames, imprimeRules, opcao, tipoPeso, tipoNeuronio);
end
if (strcmp (primeiracamadaopcao,'Adpa'))
[rede, feature_weight_vector1old] = primeiraCamadaAdpa(Xtreinamento,Ytreinamento, 'Offline', opcao, tipoPeso, tipoNeuronio);
end
if (strcmp (primeiracamadaopcao,'ECMAdpa'))
[rede, feature_weight_vector1old] = primeiraCamadaEMCAdpa(Xtreinamento,Ytreinamento, 'Offline', opcao, tipoPeso, tipoNeuronio);
end
if (strcmp (primeiracamadaopcao,'sof'))
[rede, feature_weight_vector1old] = primeiraCamadaSOF(Xtreinamento,Ytreinamento, 'Offline', opcao, DistanceType, GranLevel, tipoPeso, tipoNeuronio);
end
if (strcmp (primeiracamadaopcao,'soda'))
[rede, feature_weight_vector1old] = primeiraCamadaSoda(Xtreinamento,Ytreinamento, gridsize, 'Offline', sigma, opcao,tipoPeso, tipoNeuronio, unctr);
end
if (strcmp (primeiracamadaopcao,'sodafeedback'))
[rede, feature_weight_vector1old] = primeiraCamadaSoda(Xtreinamento,Ytreinamento, gridsize, 'Offline', sigma, opcao,tipoPeso, tipoNeuronio);
end
if (strcmp (primeiracamadaopcao,'ddc'))
[rede, feature_weight_vector1old] = primeiraCamadaDDC(Xtreinamento,Ytreinamento, InitRad, sigma, opcao, tipoPeso, tipoNeuronio);
end
if (strcmp (primeiracamadaopcao,'bfcm'))
[rede] = primeiraCamadaBayesian(Xtreinamento,Ytreinamento, gridsize, sigma, opcao, tipoPeso, tipoNeuronio);
end
if (strcmp (primeiracamadaopcao,'ibfcm'))
[rede] = primeiraCamadaInfinityBayesian(Xtreinamento,Ytreinamento, gridsize, sigma, opcao, tipoNeuronio);
end
if (strcmp (primeiracamadaopcao,'roc'))
[rede, feature_weight_vector1old] = primeiraCamadaROC(Xtreinamento,Ytreinamento, sparsity, neighbours, sigma, opcao, tipoPeso, tipoNeuronio);
end
if (strcmp (primeiracamadaopcao,'paralelTeda'))
[rede, feature_weight_vector1old] = primeiraCamadaParalelTeda(Xtreinamento,Ytreinamento, NumberofWorkers, Chunksize, sigma, opcao, tipoPeso, tipoNeuronio);
end
%% SECOND LAYER
if (strcmp (segundacamadaopcao,'bolasso'))
[rede,bestSelectedVars, indicesSelecionados] = segundaCamadaBolasso(Xtreinamento,Ytreinamento, rede, normalizarz,gamma, bt, regularizar, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, opcao, maior, menor, imprimeRules, membershipnames, primeiracamadaopcao, forgettinfactor, Yidt);
end
if (strcmp (segundacamadaopcao,'fscore'))
[rede,bestSelectedVars, indicesSelecionados] = segundaCamadaFScore(Xtreinamento,Ytreinamento, rede, normalizarz, regularizar, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, opcao, maior, menor, primeiracamadaopcao);
end

if (strcmp (segundacamadaopcao,'ard'))
[rede,bestSelectedVars, indicesSelecionados, ahn]=segundaCamadaARDAHN(Xtreinamento,Ytreinamento, rede, regularizar, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida);
end
end_time_train=cputime;
TrainingTime=end_time_train-start_time_train ; 

%% THIRD LAYER

[linhasTeste ColunasTeste]=size(Xteste);
vetorPesos=feature_weight_vector1old;
% if (strcmp (segundacamadaopcao,'ard'))
%    [YsaidaOld] = terceiraCamadaAHN(Xteste, rede,bestSelectedVars, indicesSelecionados, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, ahn);
% else
% [YsaidaOld] = terceiraCamada(Xteste, rede,bestSelectedVars, indicesSelecionados, normalizarz, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida);
% end

%Xtest=Xteste(1,:);
%Ytest=Yteste(1,:);
acertoTeste=0;
start_loop = 0;
matriz=[];
mediafeedback =[];
TP=0;
TN=0;
FP=0;
FN=0;
Xtr=Xtreinamento;
Ytr=Ytreinamento;
update=true;
for j=start_loop+1:linhasTeste
start_time_test=cputime;

Xtest= Xteste(j,:);
Ytest=Yteste(j,:);
uncte=unct(j,:);
if(isempty(Yidte)==0)
Yidts=Yidte(j,:);    
else
 Yidts=0;   
end
if (strcmp (segundacamadaopcao,'ard'))
   [Ysaida] = terceiraCamadaAHN(Xtest, rede,bestSelectedVars, indicesSelecionados, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, ahn);
else
[Ysaida] = terceiraCamada(Xtest, rede,bestSelectedVars, indicesSelecionados, normalizarz, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida,opcao);
end
%Evaluation of Samples

if(sampleSelection)
   Xtr= [Xtr;Xtest];
   [tam, ~]=size(Xtr);
   Ytr= [Ytr;Ytest];
   Xte= Xteste(1:tam/2,:);
   [sample numbercolumns]=size(Xtr);
    qn=100;
    if(sample==2669)
    sample
    end
  [q_idx] = validateSamples(Xtr,Ytr, Xte, qn);
  exist=(find(q_idx==sample));
   if(isempty(exist))
      
       update=true;
   else
   update=false;
   Xtr(sample, :) = []; % remove queried data from the dataset
   Ytr(sample, :) = []; % remove queried data from the dataset
   end
  
end

if ((strcmp (treinamento,'Evolving') ||strcmp (treinamento,'Updating')) && update==1)
    if (strcmp (primeiracamadaopcao,'soda'))
        [rede, feature_weight_vector1] = primeiraCamadaSodaEvolving(Xtest,Ytest, gridsize, treinamento, sigma, rede, opcao, tipoPeso, tipoNeuronio, uncte);
    else
        if (strcmp (primeiracamadaopcao,'sodafeedback'))
            %feedback = unifrnd(0.7,0.8,1,1);
            %feedback=unc(init);
            feedback=0.9;
            init=init+1;
            mediafeedback= [mediafeedback; feedback];
            [rede, feature_weight_vector1] = primeiraCamadaSodaEvolvingFeedback(Xtest,Ytest, gridsize, treinamento, sigma, rede, opcao, tipoPeso, feedback, tipoNeuronio);
        else
            if (strcmp (primeiracamadaopcao,'sof'))
                [rede, feature_weight_vector1] = primeiraCamadaSOFEvolving(Xtest,Ytest, treinamento, rede, opcao, DistanceType, GranLevel, tipoPeso, tipoNeuronio);
            else
                if (strcmp (primeiracamadaopcao,'Adpa'))
                    [rede, feature_weight_vector1] = primeiraCamadaAdpaEvolving(Xtest,Ytest, treinamento, rede, opcao, tipoPeso, tipoNeuronio);
                end
                if (strcmp (primeiracamadaopcao,'ECMAdpa'))
                    [rede, feature_weight_vector1] = primeiraCamadaECMAdpaEvolving(Xtest,Ytest, treinamento, rede, opcao, tipoPeso, tipoNeuronio);
                end
                if (strcmp (primeiracamadaopcao,'paralelTeda'))
                [rede, feature_weight_vector1] = primeiraCamadaParalelTedaEvolving(Xtest,Ytest, NumberofWorkers, Chunksize, rede, sigma, opcao, tipoPeso, tipoNeuronio);
end

            end
        end
    end
    vetorPesos=[vetorPesos; feature_weight_vector1];
    if (strcmp (primeiracamadaopcao,'sodafeedback'))
        [rede,bestSelectedVars, indicesSelecionados] = segundaCamadaBolassoEvolvingFeedback(Xtest,Ytest, rede, normalizarz,gamma, bt, regularizar, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, opcao, maior, menor, primeiracamadaopcao, forgettinfactor, feedback);
    else
                [rede,bestSelectedVars, indicesSelecionados] = segundaCamadaBolassoEvolving(Xtest,Ytest, rede, normalizarz,gamma, bt, regularizar, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, opcao, maior, menor, primeiracamadaopcao, forgettinfactor, Yidts);
    end
end

end_time_test=cputime;
TestingTime=end_time_test-start_time_test;

%% Decision Graph- Only use when it is 2 dimensions
if(graficoDecisao)
    
mid= funcaoGraficoDecisao(X,Y,colors);

if (plotar3d)   
funcaoGrafico3d(X,Y,mid, colors, rede,bestSelectedVars, indicesSelecionados, normalizarz, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida);
end
end

%% Test Accuracy Results.
fprintf('\n-------------------------------------------------------------------------\n')

if (strcmp (opcao,'classification'))
    
if(usarAUC)
    Ysaida=sign(Ysaida);
    Ytest(Ytest==-1,:) = 0;
    Ysaida(Ysaida==-1,:) = 0;
 [especificidade, sensitividade, T,AUC,OPTROCPT,SUBY,SUBYNAMES]= perfcurve (Ytest,Ysaida, 1);
 plot( especificidade,sensitividade)
fprintf('\n Sensitivity: %2.2f%%\n', (-OPTROCPT(1)+1)*100)
fprintf('\n Specificity: %2.2f%%\n', OPTROCPT(2)*100)
fprintf('\n AUC: %2.4f %\n', AUC)
totalsensibility(k)=(-OPTROCPT(1)+1)*100;
totalspecificity(k)=OPTROCPT(2)*100;
totalauc(k)=AUC;
end
if(label==-1)
Ysaida=sign(Ysaida);
else
Ytest=abs(Ytest);
  Ytest=round(Ytest);
end
% PlotResults(Yteste, Ysaida, 'Classification')
% plotConfMat(Yteste, Ysaida);
% C = confusionmat(Ysaida,Yteste)
 Ysaida=sign(Ysaida);
    Ytest(Ytest==-1,:) = 0;
    Ysaida(Ysaida==-1,:) = 0;
if(length( Ytest(Ysaida==Ytest)))
  acertoTeste=acertoTeste+1;
  if(Ysaida==0)
      TN=TN+1;
  else
      TP=TP+1;
  end
else
   if(Ysaida==0)
       FN=FN+1;
   else
       FP=FP+1;
   end
end
acuraciaTeste = (acertoTeste*100)/(j-start_loop);
fprintf('\n Test Accuracy: %2.2f%%\n', acuraciaTeste)
fprintf('\n Training Time: %2.2f sec. %\n', TrainingTime)
fprintf('\n Testing Time: %2.2f sec. %\n', TestingTime)
totalerroteste(j)=acuraciaTeste;
%[neuronios, ~]= size(rede.v);
%totalNeuronios(j)=neuronios;
end
if (strcmp (opcao,'regression'))
[numeroPontos numeroVariaveis] = size(Yteste);
Ysaida(Ysaida>maior,:) = maior;
    Ysaida(Ysaida<=menor,:) = menor;
PlotResults(Yteste, Ysaida, 'Regression')  
e = Yteste-Ysaida; % Calculate the difference between the output obtained and the expected output.
    erroMedio = sum(e.^2)/numeroPontos; % Calculates the average training error
    erroQuadradoMedio = sqrt(sum(e.^2)/numeroPontos); % Calculate Mean Square Training Error
    fprintf('Average test error: %.4f\n', erroMedio); % Prints the average square error on the screen.
    fprintf('Mean square test error: %.4f\n', erroQuadradoMedio); % Prints the average square error on the screen.
    fprintf('\n Training Time: %2.2f sec. %\n', TrainingTime)
    fprintf('\n Testing Time: %2.2f sec. %\n', TestingTime)
    totalerroteste(k)=erroQuadradoMedio;
    [neuronios, ~]= size(rede.v);
    totalNeuronios(j)=neuronios;
	%rede.rules

end

if (strcmp (opcao,'series'))
[numeroPontos numeroVariaveis] = size(Yteste);
Ysaida(Ysaida>maior,:) = maior;
    Ysaida(Ysaida<=0,:) = menor;
PlotResults(Yteste, Ysaida, 'Regression')  
e = Yteste-Ysaida; % Calculate the difference between the output obtained and the expected output.
    erroMedio = sum(e.^2)/numeroPontos; % Calculates the average training error
    erroQuadradoMedio = sqrt(sum(e.^2)/numeroPontos); % Calculate Mean Square Training Error
    fprintf('Average test error: %.4f\n', erroMedio); % Prints the average square error on the screen.
    fprintf('Mean square test error: %.4f\n', erroQuadradoMedio); % Prints the average square error on the screen.
    fprintf('\n Training Time: %2.2f sec. %\n', TrainingTime)
    fprintf('\n Testing Time: %2.2f sec. %\n', TestingTime)
    totalerroteste(k)=erroQuadradoMedio;
    [neuronios, ~]= size(rede.v);
    totalNeuronios(j)=neuronios;
	%rede.rules

end

if (strcmp (opcao,'multclass'))
%  Ysaida=abs(Ysaida);
%  Ysaida=round(Ysaida);
%  [sizeoutput sizecolumn]=size(Ysaida);
%          Ysaida(Ysaida>=1)=1;
%      Ysaida(Ysaida<1)=0;
%  Ytest=(Ytest);
  %Ysaida(Ysaida>=maior)=maior;
   %  Ysaida(Ysaida<menor)=menor;
    
%     Ytest=abs(Ytest);
% Ytest=round(Ytest);
% [sizeoutput sizecolumn]=size(Ytest);
%          Ytest(Ytest>=1)=1;
%      Ytest(Ytest<1)=0;
[l,c]=max(Ysaida');
        Ysaida=c';
        Ysaida=Ysaida-1; % para pegar a posicao 0 que foi feita no inicio
 Ytest=bi2de(Ytest);
saidaevaluation=isnan(Ysaida);
if(sum(saidaevaluation)==0)
%Ysaida=bi2de(Ysaida);
%  Ytest(Ytest>=maior)=maior;
%     Ytest(Ytest<menor)=menor;
%C = confusionmat(Ytest,Yteste)
%confusionchart(C);
if(length( Ytest(Ysaida==Ytest)))
  acertoTeste=acertoTeste+1;
end
matriz=[matriz ; Ysaida];
end
acuraciaTeste = (acertoTeste*100)/(j-start_loop);

%acertoTeste = length( Yteste(Ysaida==Yteste));
%acuraciaTeste = (acertoTeste*100)/length(Yteste);
fprintf('\n Test Accuracy: %2.2f%%\n', acuraciaTeste)
%fprintf('\n Training Time: %2.2f sec. %\n', TrainingTime)
%fprintf('\n Testing Time: %2.2f sec. %\n', TestingTime)
totalerroteste(j)=acuraciaTeste;
[neuronios, ~]= size(rede.v);
totalNeuronios(j)=neuronios;
%totalsensibility(k)=(-OPTROCPT(1)+1)*100;
%totalspecificity(k)=OPTROCPT(2)*100;
%totalauc(k)=AUC;
end
rede.acuraciaTeste=acuraciaTeste;
if (strcmp (treinamento,'Evolving'))
%[regrasold numeroVariaveis] = size(rede.rules);
%[regrasnew numeroVariaveis] = size(rede.newrules);
%rede.maximumSiplicity=min([abs(regrasold)*(abs(regrasnew)> abs(regrasold)),((rede.acuraciaTreino >=(rede.acuraciaTeste-lossAccuracy)))]);
%fprintf('\n Maximum Siplicity: %2.2f%%\n', rede.maximumSiplicity)
end
totaltempotreino(k)=TrainingTime;
totaltreinoteste(k)=TestingTime;
fprintf('-------------------------------------------------------------------------\n')

end
totalacuraciaApos(k)=acuraciaTeste;
end
disp(['Training time mean: ' num2str(mean(totaltempotreino))]);
disp(['Training time std: ' num2str(std(totaltempotreino))]);

disp(['Test error mean: ' num2str(mean(totalerroteste))]);
disp(['Test error std: ' num2str(std(totalerroteste))]);

disp(['Test time mean: ' num2str(mean(totaltreinoteste))]);
disp(['Test time std: ' num2str(std(totaltreinoteste))]);

disp(['Specificity mean: ' num2str(mean(totalspecificity))]);
disp(['Specificity std: ' num2str(std(totalspecificity))]);

disp(['Sensibility mean: ' num2str(mean(totalsensibility))]);
disp(['Sensibility std: ' num2str(std(totalsensibility))]);

disp(['AUC mean: ' num2str(mean(totalauc))]);
disp(['AUC std: ' num2str(std(totalauc))]);
