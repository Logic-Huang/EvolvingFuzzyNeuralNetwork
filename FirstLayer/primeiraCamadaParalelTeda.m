%=========================================================================%

% A primeira camada é composto por neurônios cujas funções de ativação 
% ~e formada pelos centros do metodo Paralell Teda
% Entradas:
% Xtreinamento- Dados de entrada destinados ao treinamento da rede
% Ytreinamento - Dados de resposta destinados ao treinamento da rede
%% a       - control the sparsity of the sparse ranking matrices, the value range is (0,1).
%% M       - control the number of neighbours for local maxima identification, the value should be larger than 0.


% Saídas:

% rede formada com as Funções de Pertinência

%=========================================================================%

function [rede, feature_weight_vector1] = primeiraCamadaParalelTeda(Xtreinamento,Ytreinamento,a, M, sigma, opcao, tipoPeso, tipoNeuronio)
[numeroPontos numeroVariaveis] = size(Xtreinamento);

% Granulação do espaço de entrada 

%% data    - data for clustering, each row represents a data sample

%% The recommended values of a and M: a=0.9; M=10.


%% NORMALIZAÇÃO DOS DADOS
[nLin, nCol] = size(Xtreinamento);

data=[Xtreinamento Ytreinamento];
rede.input.StaticData=data;
rede.input.AllData=data;
rede.input.labels=Ytreinamento;
rede.StaticData=data; %in the Evolving case
rede.StaticData2=Xtreinamento; %in the Evolving case
rede.StaticY=Ytreinamento;%in the Evolving case
[center, Results]=ParallelTEDAClustering(data,a,M);
[numeroPontos numeroVariaveis] = size(Xtreinamento);
imprime=false;

if(imprime)
[nLinRes, nColRes] = size(Results);
figure(2)
clf
Colours=distinguishable_colors(max(Results(:,nColRes)));
scatter(Results(:,1),Results(:,2),10,Colours)
%axis([0 1 0 1])
hold on
for zz=1:size(center.Centre,1)
  rectangle('Position',[center.Centre(zz,1)-center.Rad(zz,1), center.Centre(zz,2)-center.Rad(zz,2), 2*center.Rad(zz,1), 2*center.Rad(zz,2)],'Curvature',[0,1])
end 
end


[numeroRegras numeroCentros]=size(center); % Número de regras Geradas.
rede.numeroVariaveis = numeroVariaveis;% Número de variáveis do modelo
rede.numeroCentros = numeroCentros;
% Número de neurônios da primeira camada é igual a quantidade de centros

rede.numeroNeuroniosFuzzy = numeroCentros;



for i=1:numeroCentros
    for j=1:numeroVariaveis
        rede.funcaoPertinencia(j,i).centro = center(1,i);
        rede.funcaoPertinencia(j,i).sigma = sigma;
    end
       
end

k=1;
l=1;


if (strcmp (opcao,'multclass'))
Ytreinamento=bi2de(Ytreinamento);
maior=max(Ytreinamento);
Ytreinamento(Ytreinamento==maior,:) = 0;
else
    Ytreinamento=Ytreinamento;
    Ytreinamento(Ytreinamento==-1,:) = 0;
end
if (strcmp (tipoPeso,'leave'))
[feature_weight_vector1,help_measures,fishers_criterion] = LeaveOneOutSeparability(Xtreinamento,Ytreinamento,1,0);
else
[feature_weight_vector1,help_measures,sep_criterion] = SingleFeatureSeparability(Xtreinamento,Ytreinamento);
end

% Cada Neurônio Nebuloso 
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