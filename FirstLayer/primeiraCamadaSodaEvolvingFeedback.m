%=========================================================================%

% A primeira camada é composto por neurônios cujas funções de ativação 
% s~ao formadas pelo fuzzy c-means.

% Entradas:
% Xtreinamento- Dados de entrada destinados ao treinamento da rede
% Ytreinamento - Dados de resposta destinados ao treinamento da rede
% numeroFuncoesPertinencia - Quantidade de funções que vão ser utilizados no
% modelo
%obs: caso deseje trocar o tipo de função de pertinência é só
%consultar os tipos possiveis para o modelo genfis1 na documentação do
%método.


% Algoritmo de definição de regras: SODA para numeroVariaveis

% Saídas:

% rede formada com as Funções de Pertinência

%=========================================================================%

function [rede, feature_weight_vector1] = primeiraCamadaSodaEvolvingFeedback(Xtreinamento,Ytreinamento, gridsize, treinamento, sigma, rede, opcao, tipoPeso, dataFeedback)
[numeroPontos numeroVariaveis] = size(Xtreinamento);
% Granulação do espaço de entrada 



data=Xtreinamento;
rede.input.StreamingData=data;
rede.input.oldCenter=rede.center;
rede.input.oldSigma=rede.sigma;
rede.input.labels=Ytreinamento;
[center,ModeNumber,Members,Membernumber,IDX,Boxparameter]=SODAUncertainly(rede.input,gridsize,'Evolving', dataFeedback);
%rede.input.MatrizCluster=MatrizCluster;

[numeroRegras numerocentros]=size(center); % Número de regras Geradas.
%rede.numeroVariaveis = numeroVariaveis;% Número de variáveis do modelo
%rede.numeroCentros = numerocentros;% O número de funções de pertinência é definido na entrada do modelo
% Número de neurônios da primeira camada é igual a quantidade de centros

%rede.numeroNeuroniosFuzzy = numeroRegras;

T=unique(IDX);
% for i=1:1:length(T)
% colors = {'b.','r.','k.','gd','yd','kd','md', 'bx','cx','rx','gx','yx','kx','mx', 'bo','co','ro','go','yo','ko','mo'};
% plot(data(IDX==T(i),1),data(IDX==T(i),2),colors{i},'linewidth',1,'markersize',8)
% hold on
% end
% hold on
% grid on
% xlabel('x-axis')
% ylabel('y-axis')
% set(gca, 'FontSize', 14)
%  q=1;
%   for p=1:1:numerocentros
%       if(q>21)
%           q=1;
%       end
%           plot(center(1,p),center(2,p),'k.','linewidth',2,'markersize',15)
%       q=q+1;
%   end
% hold off
rede.oldfuncaoPertinencia=rede.funcaoPertinencia;
for i=1:size(center,1)
    for j=1:numeroVariaveis
        rede.funcaoPertinencia(j,i).centro = center(i,j);
        rede.funcaoPertinencia(j,i).sigma = Boxparameter.SIGMA(i,1);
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
rede.oldneuroniofuzzy=rede.neuronioFuzzy;
rede.StaticData2=[rede.StaticData2; Xtreinamento];
rede.StaticY= [rede.StaticY; Ytreinamento];
rede.StaticY(rede.StaticY==-1,:) = 0;
if (strcmp (tipoPeso,'leave'))
[feature_weight_vector1,help_measures,fishers_criterion] = LeaveOneOutSeparability(rede.StaticData2,rede.StaticY,1,0);
else
[feature_weight_vector1,help_measures,sep_criterion] = SingleFeatureSeparability(rede.StaticData2,rede.StaticY);
end

if(rede.numeroNeuroniosFuzzy < numeroRegras)
for i=1:numeroRegras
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
end