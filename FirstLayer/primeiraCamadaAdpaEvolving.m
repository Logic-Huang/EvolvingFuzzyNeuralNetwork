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

function [rede, feature_weight_vector1] = primeiraCamadaAdpaEvolving(Xtreinamento,Ytreinamento, treinamento, rede, opcao, tipoPeso, tipoNeuronio)
[numeroPontos numeroVariaveis] = size(Xtreinamento);

% Granulação do espaço de entrada 

%Autonomous Data Partitioning Algorithm


%% NORMALIZAÇÃO DOS DADOS
[nLin, nCol] = size(Xtreinamento);
[numeroPontos numeroVariaveis] = size(Xtreinamento);
data=[Xtreinamento];
[numeroPontos numeroVariaveis] = size(data);
if (strcmp (treinamento,'Evolving'))
Input.StreamingData=data; % Input data
Input.SystemParams=rede.SystemParams;
Input.matrixCC=rede.matrixCC;
Input.labels=Ytreinamento;
end
if (strcmp (treinamento,'Updating'))
Input.NewData=data; % Input data
Input.HistoricalData=rede.StaticData; % Input data
Input.StaticData=rede.StaticData; % Input data
Input.StreamingData=data; % Input data
%[Output]=AutonomousDataPartitioning(Input,'Offline');
Input.SystemParams=rede.SystemParams;
Input.matrixCC=rede.matrixCC;
Input.labels=Ytreinamento;
end
Input.opcao=opcao;
[Output]=AutonomousDataPartitioning(Input,treinamento, rede.matrixCC);
rede.StaticData=[rede.StaticData; data];
rede.matrixCC=Output.matrixCC;
rede.SystemParams=Output.SystemParams;
% figure
% T=unique(Output.IDX);
% for i=1:1:length(T)
% colors = {'b.','r.','k.','gd','yd','kd','md', 'bx','cx','rx','gx','yx','kx','mx', 'bo','co','ro','go','yo','ko','mo'};
% plot(data(Output.IDX==T(i),1),data(Output.IDX==T(i),2),colors{i},'linewidth',1,'markersize',8)
% hold on
% end
% hold on
% grid on
% xlabel('x-axis')
% ylabel('y-axis')
% set(gca, 'FontSize', 14)
%  q=1;
%   for p=1:1:Output.C
%       if(q>21)
%           q=1;
%       end
%           plot(center(1,p),center(2,p),'k.','linewidth',2,'markersize',15)
%       q=q+1;
%   end
% hold off

[numeroCentros numeroRegras]=size(Output.C); % Número de regras Geradas.
rede.numeroVariaveis = numeroVariaveis;% Número de variáveis do modelo
rede.numeroCentros = numeroCentros;
% Número de neurônios da primeira camada é igual a quantidade de centros

rede.numeroNeuroniosFuzzy = numeroCentros;


rede.oldfuncaoPertinencia=rede.funcaoPertinencia;
for i=1:rede.numeroNeuroniosFuzzy
    for j=1:numeroVariaveis
        rede.funcaoPertinencia(j,i).centro = Output.C(i,j);
        if(isempty(Output.SIGMA))
             rede.funcaoPertinencia(j,i).sigma = 0.1; 
        else
         rede.funcaoPertinencia(j,i).sigma = Output.SIGMA(i,1); 
        end
       
end
end
k=1;
l=1;
rede.oldneuroniofuzzy=rede.neuronioFuzzy;

if (strcmp (opcao,'multclass'))
Ytreinamento=bi2de(Ytreinamento);
maior=max(Ytreinamento);
Ytreinamento(Ytreinamento==maior,:) = 0;
else
    Ytreinamento=Ytreinamento;
    Ytreinamento(Ytreinamento==-1,:) = 2;
end
rede.StaticData2=[rede.StaticData2; Xtreinamento];
rede.StaticY= [rede.StaticY; Ytreinamento];
rede.StaticY(rede.StaticY==-1,:) = 0;
if (strcmp (tipoPeso,'leave'))
[feature_weight_vector1,help_measures,fishers_criterion] = LeaveOneOutSeparability(rede.StaticData2,rede.StaticY,1,0);
else
[feature_weight_vector1,help_measures,sep_criterion] = SingleFeatureSeparability(rede.StaticData2,rede.StaticY);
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
        %pesos=rand(1,1,2);
        rede.neuronioFuzzy(i).g = rand; % elemento identidade
    rede.neuronioFuzzy(i).g2 = rand; % elemento identidade para uni-nullnorm
    end      
end

end