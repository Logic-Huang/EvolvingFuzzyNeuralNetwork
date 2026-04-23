%=========================================================================%
% Author:  Paulo Vitor de Campos Souza                                     %
%                                                                         %
% Inicial date:   22/02/2015 - 16:32
% settings: 25/05/2020 - 13:27
%=========================================================================%

%% LIMPA WORKSPACE, LIMPA JANELA DE COMANDOS E FECHA GRÁFICOS
clear
clc
close all
warning('off','all');
totaltempotreino=0;
totaltreinoteste=0;
totalerrotreino=0;
totalerroteste=0;
totalerrotesteOld=0;
totalsensibility=0;
totalspecificity=0;
totalauc=0;
for k=1:30
%% VARIÁVEIS LÓGICAS DO PROBLEMA
normalizarz=true; %só normalizar os neurônios z
regularizar=false; %modelo regularizado pelo bolasso
usarAUC=true;
plotarDados = false; %plotar as dimensões da base
imprimePertinencia=false;% imprimir pertinencia ANFIS
graficoDecisao=false; %mostra o espaco de decisao, para datasets de duas dimensões.
plotar3d=false; %plotar o gráfico 3d
imprimeRules=true;% Print all rules

if(regularizar == false)
normalizarz=false;    
end    
if(normalizarz)
    normalizar = false; % normalizar os dados
    else
    normalizar=true;
end
%% %% VARIÁVEIS NUMÉRICAS E LITERAIS DO PROBLEMA    

opcao='classification'; %classification or regression or multclass or series
membershipnames={'m1', 'm2', 'm3', 'm4','m5', 'm6','m7', 'm8', 'm9', 'm10'};% If you choice to print fuzzy rules, define dimensions for the problem. Put then in logical sequence
tipofuncaoPertinencia='gaussmf';% or gaussmf or trimf
primeiracamadaopcao='soda';% or anfis or soda or Adpa or ddc or bfcm or ibfcm or roc or paralelTeda or ECMAdpa or sof
segundacamadaopcao='bolasso';% bolasso or fscore or ard
tipoNeuronio='uninullneuron';%or andneuron or orneuron or unineuron or nullneuron or uninullneuron or nullunineuron or 2nullunineuron
treinamento='Evolving'; % ou Evolving ou Offline  ou Updating (Soda Adpa)
tipoNeuronioSaida='leakyrelu'; %ou linear, sigmoid,sine, tribas, radbas, gauss, raf, relu, elu, leakyrelu, soft-max, ahn
colors = {'b.','c.','r.','g.','y.'};
numeroFuncoesPertinencia=5; %Anfis
tipoPeso= 'single'; %single or leave or rand
DistanceType='Cosine';  %  'Mahalanobis', 'Cosine' or 'Euclidean' SOF
GranLevel=1;                % Level of granularity (Once being fixed in offline training stage, it cannot be changed further)- SOF
gridsize=8; % % The gird size (Soda and bfcm ibfcm)
sigma=0.1; %all
bt = 16;   %bolasso
gamma = 0.6; %bolasso
sparsity=0.5; % ROC
neighbours=5; % ROC
NumberofWorkers=3; %paralelTeda
Chunksize=1000; %paralelTeda
InitRad=0.001; %(ddc)
lossAccuracy=3.00;
forgettinfactor=0.1;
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
%file=fopen('names.names', 'r');
%formatSpec = '%s';
%nomestext=textscan(file, formatSpec);
%countwords=nomestext{1};
%[numerlinesNames numbercolumns]=size(countwords);
%fclose(file);
% -- Dimension of the data -
[nLin, nCol] = size(data);
X = data(:,1:nCol-1);
Y = data(:,nCol);
%X = data.RawEEGData;
 %Y = data.Labels;
  maior=max(Y);
 menor=min(Y);
% -- Positive Class: y = 1; Negative Class: y = -1 (Binary Problems)
if (strcmp (opcao,'classification'))
Y(Y==0,:) = -1;
Y(Y==2,:) = -1;
end

%For EFHNN
if (strcmp (segundacamadaopcao,'ard'))
tipoNeuronioSaida='ahn';
tipoPeso= 'rand';
end

if (strcmp (tipoNeuronioSaida,'ahn'))
segundacamadaopcao='ard';
tipoPeso= 'rand';
end
[nLinC, nColC]=size(unique(Y));
if (strcmp (segundacamadaopcao,'ard'))
tipoNeuronioSaida='ahn';
end

% Use a Identity matriz related to the number of outputs
if (strcmp (opcao,'multclass'))
if(nLinC>3)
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
end
Y=Y-menor;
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
    %X=X./ sum(X);
 end

[trainInd, valInd, testInd] = dividerand (nLin,0.80,0.0,0.20); % randomiza e divide as amostras conforme os percentuais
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

% - Test Set -
Xteste = X(testInd,:); 
Yteste = Y(testInd,:);
Yidt=[];
Yidte=[];
if (strcmp (opcao,'multclass'))
    if (strcmp (tipoNeuronioSaida,'ahn')||strcmp (primeiracamadaopcao,'sof'))
        maior=max(Yteste);
 menor=min(Yteste);
    else
         if(nLinC>3)
       Yidt=Yid(trainInd,:);
       Yidte=Yid(testInd,:);
    end
maior=max(bi2de(Yteste));
 menor=min(bi2de(Yteste));
    end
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
[rede] = primeiraCamadaSoda(Xtreinamento,Ytreinamento, gridsize, 'Offline', sigma, opcao, tipoPeso, tipoNeuronio, 1);
end
if (strcmp (primeiracamadaopcao,'ddc'))
[rede] = primeiraCamadaDDC(Xtreinamento,Ytreinamento, InitRad, sigma, opcao, tipoPeso, tipoNeuronio);
end
if (strcmp (primeiracamadaopcao,'bfcm'))
[rede] = primeiraCamadaBayesian(Xtreinamento,Ytreinamento, gridsize, sigma, opcao, tipoPeso, tipoNeuronio);
end
if (strcmp (primeiracamadaopcao,'ibfcm'))
[rede] = primeiraCamadaInfinityBayesian(Xtreinamento,Ytreinamento, gridsize, sigma,opcao, tipoPeso, tipoNeuronio);
end
if (strcmp (primeiracamadaopcao,'roc'))
[rede] = primeiraCamadaROC(Xtreinamento,Ytreinamento, sparsity, neighbours, sigma, opcao, tipoPeso, tipoNeuronio);
end
if (strcmp (primeiracamadaopcao,'paralelTeda'))
[rede] = primeiraCamadaParalelTeda(Xtreinamento,Ytreinamento, NumberofWorkers, Chunksize, sigma, opcao, tipoPeso, tipoNeuronio);
end

if (strcmp (treinamento,'Evolving') ||strcmp (treinamento,'Updating'))
    if (strcmp (primeiracamadaopcao,'soda'))
        [rede] = primeiraCamadaSodaEvolving(Xteste,Yteste, gridsize, treinamento, sigma, rede, opcao, tipoPeso, tipoNeuronio,1);
    else
        if (strcmp (primeiracamadaopcao,'Adpa'))
            matriz=[];
            [rede, feature_weight_vector1new] = primeiraCamadaAdpaEvolving(Xteste,Yteste, treinamento, rede, opcao, tipoPeso, tipoNeuronio);
        else
            if (strcmp (primeiracamadaopcao,'ECMAdpa'))
                [rede, feature_weight_vector1] = primeiraCamadaECMAdpaEvolving(Xtest,Ytest, treinamento, rede, opcao, tipoPeso, tipoNeuronio);
            else
                if (strcmp (primeiracamadaopcao,'sof'))
                    [rede, feature_weight_vector1] = primeiraCamadaSOFEvolving(Xteste,Yteste, treinamento, rede, opcao, DistanceType, GranLevel, tipoPeso, tipoNeuronio);
                    
                end
            end
        end
    end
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

start_time_test=cputime;

if (strcmp (treinamento,'Evolving') ||strcmp (treinamento,'Updating'))
if (strcmp (segundacamadaopcao,'bolasso'))
[rede,bestSelectedVars, indicesSelecionados] = segundaCamadaBolassoEvolving(Xtreinamento,Ytreinamento, rede, normalizarz,gamma, bt, regularizar, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, opcao, maior, menor, primeiracamadaopcao, forgettinfactor, Yidte);
[Ysaida] = terceiraCamada(Xteste, rede,bestSelectedVars, indicesSelecionados, normalizarz, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, opcao);
else
    if (strcmp (segundacamadaopcao,'ard'))
        [Ysaida] = terceiraCamadaAHN(Xteste, rede,bestSelectedVars, indicesSelecionados, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, ahn);
    else
        [Ysaida] = terceiraCamada(Xteste, rede,bestSelectedVars, indicesSelecionados, normalizarz, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida);
    end
end
else
    if (strcmp (segundacamadaopcao,'ard'))
        [Ysaida] = terceiraCamadaAHN(Xteste, rede,bestSelectedVars, indicesSelecionados, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, ahn);
    else
        [Ysaida] = terceiraCamada(Xteste, rede,bestSelectedVars, indicesSelecionados, normalizarz, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida);
    end
end
%     if (strcmp (segundacamadaopcao,'bolasso'))
%         [rede,bestSelectedVars, indicesSelecionados] = segundaCamadaBolassoEvolving(Xtreinamento,Ytreinamento, rede, normalizarz,gamma, bt, regularizar, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, opcao, maior, menor, primeiracamadaopcao, forgettinfactor);
%     end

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
    Yteste(Yteste==-1,:) = 0;
    Ysaida(Ysaida==-1,:) = 0;
 [especificidade, sensitividade, T,AUC,OPTROCPT,SUBY,SUBYNAMES]= perfcurve (Yteste,Ysaida, 1);
 plot( especificidade,sensitividade)
fprintf('\n Sensitivity: %2.2f%%\n', (-OPTROCPT(1)+1)*100)
fprintf('\n Specificity: %2.2f%%\n', OPTROCPT(2)*100)
fprintf('\n AUC: %2.4f %\n', AUC)
end
Ysaida=sign(Ysaida);
% PlotResults(Yteste, Ysaida, 'Classification')
% plotConfMat(Yteste, Ysaida);
 C = confusionmat(Ysaida,Yteste)
% acertoTeste1 = length( Yteste(YsaidaOld==Yteste));
% acuraciaTeste1 = (acertoTeste1*100)/length(Yteste);
% fprintf('\n Test Accuracy Offline: %2.2f%%\n', acuraciaTeste1)
acertoTeste = length( Yteste(Ysaida==Yteste));
acuraciaTeste = (acertoTeste*100)/length(Yteste);
fprintf('\n Test Accuracy: %2.2f%%\n', acuraciaTeste)
fprintf('\n Training Time: %2.2f sec. %\n', TrainingTime)
fprintf('\n Testing Time: %2.2f sec. %\n', TestingTime)
totalerroteste(k)=acuraciaTeste;
% totalerrotesteOld(k)=acuraciaTeste1;
totalsensibility(k)=(-OPTROCPT(1)+1)*100;
totalspecificity(k)=OPTROCPT(2)*100;
totalauc(k)=AUC;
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
	%rede.rules

end

if (strcmp (opcao,'multclass'))
Ysaida=abs(Ysaida);
Ysaida=round(Ysaida);
[sizeoutput sizecolumn]=size(Ysaida);
[Li,Co]=size(Ysaida);
Yteste=bi2de(Yteste);
if(Co>1)
        Ysaida(Ysaida>=1)=1;
    Ysaida(Ysaida<1)=0;
Ysaida=bi2de(Ysaida);
end
%      YsaidaOld=sign(YsaidaOld);
    %Yteste(Yteste==-1,:) = 0;
%     YsaidaOld(YsaidaOld==-1,:) = 0;
%PlotResults(Yteste, Ysaida, 'Classification')
 Ysaida(Ysaida>=maior)=maior;
    Ysaida(Ysaida<menor)=menor;
C = confusionmat(Ysaida,Yteste)
%confusionchart(C);
% acertoTeste1 = length( Yteste(YsaidaOld==Yteste));
% acuraciaTeste1 = (acertoTeste1*100)/length(Yteste);
% fprintf('\n Test Accuracy Offline: %2.2f%%\n', acuraciaTeste1)
acertoTeste = length( Yteste(Ysaida==Yteste));
acuraciaTeste = (acertoTeste*100)/length(Yteste);
fprintf('\n Test Accuracy: %2.2f%%\n', acuraciaTeste)
fprintf('\n Training Time: %2.2f sec. %\n', TrainingTime)
fprintf('\n Testing Time: %2.2f sec. %\n', TestingTime)
totalerroteste(k)=acuraciaTeste;
%totalsensibility(k)=(-OPTROCPT(1)+1)*100;
%totalspecificity(k)=OPTROCPT(2)*100;
%totalauc(k)=AUC;
end
if (strcmp (opcao,'multclass')||strcmp (opcao,'classification'))
rede.acuraciaTeste=acuraciaTeste;
end
totaltempotreino(k)=TrainingTime;
totaltreinoteste(k)=TestingTime;
fprintf('-------------------------------------------------------------------------\n')



end
disp(['Training time mean: ' num2str(mean(totaltempotreino))]);
disp(['Training time std: ' num2str(std(totaltempotreino))]);

disp(['Accuracy  mean: ' num2str(mean(totalerroteste))]);
disp(['Accuracy  std: ' num2str(std(totalerroteste))]);

disp(['Test time mean: ' num2str(mean(totaltreinoteste))]);
disp(['Test time std: ' num2str(std(totaltreinoteste))]);

disp(['Specificity mean: ' num2str(mean(totalspecificity))]);
disp(['Specificity std: ' num2str(std(totalspecificity))]);

disp(['Sensibility mean: ' num2str(mean(totalsensibility))]);
disp(['Sensibility std: ' num2str(std(totalsensibility))]);

disp(['AUC mean: ' num2str(mean(totalauc))]);
disp(['AUC std: ' num2str(std(totalauc))]);
