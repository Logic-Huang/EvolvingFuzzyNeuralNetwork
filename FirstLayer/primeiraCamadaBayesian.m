%=========================================================================%

% A primeira camada é composto por neurônios cujas funções de ativação 
% s~ao formadas pelo BAYESIAN.

% Entradas:
% Xtreinamento- Dados de entrada destinados ao treinamento da rede
% Ytreinamento - Dados de resposta destinados ao treinamento da rede
% numeroFuncoesPertinencia - Quantidade de funções que vão ser utilizados no
% modelo
%obs: caso deseje trocar o tipo de função de pertinência é só
%consultar os tipos possiveis para o modelo genfis1 na documentação do
%método.


% Algoritmo de definição de regras: Bayesian Fuzzy Clustering

% Saídas:

% rede formada com as Funções de Pertinência

%=========================================================================%

function [rede] = primeiraCamadaBayesian(Xtreinamento,Ytreinamento, gridsize, sigma, opcao, tipoPeso, tipoNeuronio)
[numeroPontos numeroVariaveis] = size(Xtreinamento);
% Granulação do espaço de entrada 


data=[Xtreinamento Ytreinamento];
p1 = bfc_params;
p1.re_seed_rng = false;
p1.n_comp = gridsize;
p1.m = gridsize;
p1.n_iter = 100;
p1.alpha = 1;
p1.fcm_init = true;

[center,U,ll,trace] = bfc_sampler(data,p1);

[numeroRegras numerocentros]=size(center); % Número de regras Geradas.
rede.numeroVariaveis = numeroVariaveis;% Número de variáveis do modelo
rede.numeroCentros = numerocentros;% O número de funções de pertinência é definido na entrada do modelo
% Número de neurônios da primeira camada é igual a quantidade de centros

rede.numeroNeuroniosFuzzy = numeroRegras;



for i=1:size(center,1)
    for j=1:numeroVariaveis
        rede.funcaoPertinencia(j,i).centro = center(i,j);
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
    rede.neuronioFuzzy(i).w = feature_weight_vector1; % Pesos do Neurônio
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