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

function [rede, feature_weight_vector1] = primeiraCamadaAdpa(Xtreinamento,Ytreinamento, treinamento, opcao, tipoPeso, tipoNeuronio)
[numeroPontos numeroVariaveis] = size(Xtreinamento);

% Granulação do espaço de entrada 

%Autonomous Data Partitioning Algorithm


%% NORMALIZAÇÃO DOS DADOS
[nLin, nCol] = size(Xtreinamento);
[numeroPontos numeroVariaveis] = size(Xtreinamento);
data=[Xtreinamento];
[numeroPontos numeroVariaveis] = size(data);
Input.StaticData=data; % Input data
    Input.labels=Ytreinamento;
Input.opcao=opcao;
matrixCC=[];
[Output]=AutonomousDataPartitioning(Input,treinamento, matrixCC);
Input.SystemParams=Output.SystemParams;
rede.matrixCC=Output.matrixCC;
%  figure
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
rede.StaticData=data; %in the Evolving case
rede.StaticData2=data; %in the Evolving case
rede.SystemParams=Input.SystemParams;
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

if (strcmp (opcao,'multclass'))
    [Li,Co]=size(Ytreinamento);
    if(Co>1)
Ytreinamento=bi2de(Ytreinamento);
    else
     Ytreinamento=Ytreinamento;
    end
maior=max(Ytreinamento);
Ytreinamento(Ytreinamento==maior,:) = 0;
else
    Ytreinamento=Ytreinamento;
    Ytreinamento(Ytreinamento==-1,:) = 0;
end
rede.StaticY=Ytreinamento;%in the Evolving case
if (strcmp (tipoPeso,'leave'))
[feature_weight_vector1,help_measures,fishers_criterion] = LeaveOneOutSeparability(Xtreinamento,Ytreinamento,1,0);
else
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