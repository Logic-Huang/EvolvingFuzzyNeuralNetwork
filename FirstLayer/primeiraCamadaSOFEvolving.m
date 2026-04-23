%=========================================================================%

% A primeira camada é composto por neurônios cujas funções de ativação 
% ~e formada pelos centros do metodo Autonomous Data Partitioning Algorithm

% Entradas:
% Xtreinamento- Dados de entrada destinados ao treinamento da rede
% Ytreinamento - Dados de resposta destinados ao treinamento da rede
% numeroFuncoesPertinencia - Quantidade de funções que vão ser utilizados no


% Saídas:

% rede formada com as Funções de Pertinência

%=========================================================================%

function [rede, feature_weight_vector1] = primeiraCamadaSOFEvolving(Xtreinamento,Ytreinamento, treinamento, rede, opcao, DistanceType, GranLevel, tipoPeso, tipoNeuronio)
[numeroPontos numeroVariaveis] = size(Xtreinamento);

% Granulação do espaço de entrada 

%Autonomous Data Partitioning Algorithm


%% NORMALIZAÇÃO DOS DADOS
[nLin, nCol] = size(Xtreinamento);
[numeroPontos numeroVariaveis] = size(Xtreinamento);
data=[Xtreinamento];
[numeroPontos numeroVariaveis] = size(data);
Input=rede.Input;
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
rede.oldfuncaoPertinencia=rede.funcaoPertinencia;
[numeroCentros numeroRegras]=size(Output.C); % Número de regras Geradas.
rede.numeroVariaveis = numeroVariaveis;% Número de variáveis do modelo
rede.numeroCentros = numeroCentros;
% Número de neurônios da primeira camada é igual a quantidade de centros

rede.numeroNeuroniosFuzzy = numeroCentros;


rede.oldfuncaoPertinencia=rede.funcaoPertinencia;
for i=1:rede.numeroNeuroniosFuzzy
    for j=1:numeroVariaveis
        rede.funcaoPertinencia(j,i).centro = Output.C(i,j);
        rede.funcaoPertinencia(j,i).sigma = Output.SIGMA(i,1);
    end
       
end

k=1;
l=1;
rede.oldneuroniofuzzy=rede.neuronioFuzzy;

if (strcmp (opcao,'multclass'))
%Ytreinamento=bi2de(Ytreinamento);
%rede.maior=max(Ytreinamento);
%Ytreinamento(Ytreinamento==rede.maior,:) = 0;
else
    Ytreinamento=Ytreinamento;
    Ytreinamento(Ytreinamento==-1,:) = 0;
end
rede.StaticData2=[rede.StaticData2; Xtreinamento];
rede.StaticY= [rede.StaticY; Ytreinamento];
rede.StaticY(rede.StaticY==-1,:) = 0;
if (strcmp (tipoPeso,'leave'))
[feature_weight_vector1,help_measures,fishers_criterion] = LeaveOneOutSeparability(rede.StaticData2,rede.StaticY,1,0);
end
if (strcmp (tipoPeso,'single'))
[feature_weight_vector1,help_measures,sep_criterion] = SingleFeatureSeparability(rede.StaticData2,rede.StaticY);
end
if (strcmp (tipoPeso,'local'))
xTram=Xtreinamento;
yTram=Ytreinamento;
rede1=rede;
feature_weight_vector1=[];
if (strcmp (tipoPeso,'local'))
    for k=1:numeroVariaveis
        X=[];
        xTram=Xtreinamento;
        yTram=Ytreinamento;
        for m=1:3
        X(m) = Xtreinamento(:,k)+m-4;
        end
        for m=1:3
        X(m+3) = Xtreinamento(:,k)+m;
        end
        for m=1:6
        Xtreinamento(k) = X(m);
        xTram=[xTram; Xtreinamento];
        yTram=[yTram; Ytreinamento];
        end
        [feature_weight_vector, rede1] = LocalFeatureWeight(xTram,yTram, rede1, opcao, tipoNeuronio);
    feature_weight_vector1=[feature_weight_vector1, feature_weight_vector];
    rede1=rede1;
    end
    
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