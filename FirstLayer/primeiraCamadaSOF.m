%=========================================================================%

% A primeira camada é composto por neurônios cujas funções de ativação 
% ~e formada pelos centros do metodo Autonomous Data Partitioning Algorithm

% Entradas:
% Xtreinamento- Dados de entrada destinados ao treinamento da rede
% Ytreinamento - Dados de resposta destinados ao treinamento da rede
% treinamento - Tipo de treinamento


% Saídas:

% rede formada com as Funções de Pertinência

%=========================================================================%

function [rede, feature_weight_vector1] = primeiraCamadaSOF(Xtreinamento,Ytreinamento, treinamento, opcao, DistanceType, GranLevel, tipoPeso, tipoNeuronio)
[numeroPontos numeroVariaveis] = size(Xtreinamento);

% Granulação do espaço de entrada 

%Self-organising fuzzy logic classifier


%% NORMALIZAÇÃO DOS DADOS
[nLin, nCol] = size(Xtreinamento);
[numeroPontos numeroVariaveis] = size(Xtreinamento);
data=[Xtreinamento];
[numeroPontos numeroVariaveis] = size(data);
Input.TrainingData=data;    % Input data samples
if (strcmp (opcao,'multclass'))
Ytreinamento=bi2de(Ytreinamento);
end
Input.TrainingLabel=Ytreinamento;   % Labels of the input data samples
%matrixCC=[];
[Output]=SOF(Input,GranLevel, treinamento, DistanceType);
rede.Input=Output;
Output.C=Output.TrainedClassifier.C;
Output.SIGMA= Output.TrainedClassifier.sigma;


%rede.matrixCC=Output.matrixCC;
%  figure
% dimension1=4;
% dimension2=7;
%  T=unique(Output.IDX);
%  for i=1:1:length(T)
%  plot(data(Output.IDX==T(i),dimension1),data(Output.IDX==T(i),dimension2),'k.','linewidth',0.5,'markersize',10)
%         
%  hold on
%  end
%  hold on
%  grid on
%  xlabel('T Stage')
%  ylabel('Grade')
%  set(gca, 'FontSize', 14)
%  
%  [numeroCentros numeroRegras]=size(Output.C); % Número de regras Geradas.
%  colors = {'bd','rd','cd','gd','yd','kd','md', 'bx','cx','rx','gx','yx','kx','mx', 'bo','co','ro','go','yo','ko','mo'};
%  q=1;
%  for p=1:1:numeroRegras
%      if(q>21)
%          q=1;
%      end
%      if(p~=1)
%  plot(Output.C(:,4),Output.C(:,p),colors{q},'linewidth',2,'markersize',10)
%      end
%  q=q+1;
%  end
% hold off
% end

[numeroCentros numeroRegras]=size(Output.C); % Número de regras Geradas.
rede.numeroVariaveis = numeroVariaveis;% Número de variáveis do modelo
rede.numeroCentros = numeroCentros;
rede.StaticData=data; %in the Evolving case
rede.StaticData2=data; %in the Evolving case
% Número de neurônios da primeira camada é igual a quantidade de centros

rede.numeroNeuroniosFuzzy = numeroCentros;



for i=1:rede.numeroNeuroniosFuzzy
    for j=1:numeroVariaveis
        rede.funcaoPertinencia(j,i).centro = Output.C(i,j);
        rede.funcaoPertinencia(j,i).sigma = Output.SIGMA(i,1);
    end
       
end

k=1;
l=1;

    Ytreinamento=Ytreinamento;
    Ytreinamento(Ytreinamento==-1,:) = 0;
rede.StaticY=Ytreinamento;%in the Evolving case
if (strcmp (opcao,'multclass'))
%Ytreinamento=bi2de(Ytreinamento);
%rede.maior=max(Ytreinamento);
%Ytreinamento(Ytreinamento==rede.maior,:) = 0;
else
    Ytreinamento=Ytreinamento;
    Ytreinamento(Ytreinamento==-1,:) = 0;
end
feature_weight_vector1=[];
if (strcmp (tipoPeso,'leave'))
[feature_weight_vector1,help_measures,fishers_criterion] = LeaveOneOutSeparability(Xtreinamento,Ytreinamento,1,0);
end
if (strcmp (tipoPeso,'single'))
[feature_weight_vector1,help_measures,sep_criterion] = SingleFeatureSeparability(Xtreinamento,Ytreinamento);
end
for i=1:rede.numeroNeuroniosFuzzy
    if (strcmp (tipoPeso,'rand')) 
    rede.neuronioFuzzy(i).w = rand(1,numeroVariaveis); % Pesos do Neurônio
    else
    rede.neuronioFuzzy(i).w = feature_weight_vector1; % Pesos do Neurônio
    end
    if (strcmp (tipoNeuronio,'uninullneuron')||strcmp (tipoNeuronio,'nullunineuron'))
    pesos=randi([0 1],1,3);
    pesos=sort(pesos);
    rede.neuronioFuzzy(i).g = pesos(3); % elemento identidade
    rede.neuronioFuzzy(i).g2 = pesos(1); % elemento identidade para uni-nullnorm
    rede.neuronioFuzzy(i).z = pesos(2); % elemento identidade para uni-nullnorm
    elseif (strcmp (tipoNeuronio,'2nullunineuron'))
        pesos=randi([0 1],1,2);
         rede.neuronioFuzzy(i).g = pesos(1); % elemento identidade
    rede.neuronioFuzzy(i).g2 = pesos(2); % elemento identidade para uni-nullnorm
    else
        pesos=rand(1,1,2);
        rede.neuronioFuzzy(i).g = pesos(1); % elemento identidade
    rede.neuronioFuzzy(i).g2 = pesos(2); % elemento identidade para uni-nullnorm
    end      
end


end