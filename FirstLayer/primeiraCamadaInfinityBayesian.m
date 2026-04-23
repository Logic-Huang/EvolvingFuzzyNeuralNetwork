%=========================================================================%


% Entradas:
% Xtreinamento- Dados de entrada destinados ao treinamento da rede
% Ytreinamento - Dados de resposta destinados ao treinamento da rede
% gridsize - Numero de divisoes.



% Algoritmo de definição de regras: IBFC

% Saídas:

% rede formada com as Funções de Pertinência

%=========================================================================%

function [rede] = primeiraCamadaInfinityBayesian(Xtreinamento,Ytreinamento, gridsize,sigma, opcao, tipoPeso, tipoNeuronio)
[numeroPontos numeroVariaveis] = size(Xtreinamento);
% Granulação do espaço de entrada 


data=[Xtreinamento Ytreinamento];
pr = ibfc_pf_params();
pr.m = gridsize;
pr.n_particles = 50;
pr.max_iter = 30;
pr.converge_iter = 50;
pr.alpha = 0.5;

[center,U,ll,trace] = ibfc_pf(data,pr);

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