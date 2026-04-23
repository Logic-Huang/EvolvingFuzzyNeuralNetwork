%=========================================================================%

% Entradas:
% Xtreinamento- Dados de entrada destinados ao treinamento da rede
% Ytreinamento - Dados de resposta destinados ao treinamento da rede
% gridsize - Quantidade de funções que vão ser utilizados na divisao
% tipo de treinamento- Offline ou evolving.



% Algoritmo de definição de regras: Self-organisind Direction Aware-SODA
% Versao Evolving e Offline

% Saídas:

% rede formada com as Funções de Pertinência

%=========================================================================%

function [rede, feature_weight_vector1] = primeiraCamadaSoda(Xtreinamento,Ytreinamento, gridsize, treinamento, sigma, opcao, tipoPeso, tipoNeuronio, unc)
[numeroPontos numeroVariaveis] = size(Xtreinamento);
% Granulação do espaço de entrada 

%% Self-organising Direction-Aware Data Partitioning (offline version)

%data=[Xtreinamento Ytreinamento];
if (strcmp (opcao,'multclass'))
Ytreinamento=bi2de(Ytreinamento);
% rede.maior=max(Ytreinamento);
% Ytreinamento(Ytreinamento==rede.maior,:) = 0;
else
    Ytreinamento=Ytreinamento;
    Ytreinamento(Ytreinamento==-1,:) = 0;
end
feature_weight_vector1=[];
if (strcmp (tipoPeso,'leave'))
%[feature_weight_vector1,help_measures,fishers_criterion] = LeaveOneOutSeparabilityCertainty(Xtreinamento,Ytreinamento,unc,1,0);
[feature_weight_vector1,help_measures,fishers_criterion] = LeaveOneOutSeparability(Xtreinamento,Ytreinamento,1,0);
rede.help_measures=help_measures;
end
if (strcmp (tipoPeso,'single'))
[feature_weight_vector1,help_measures,sep_criterion] = SingleFeatureSeparability(Xtreinamento,Ytreinamento);
rede.help_measures=help_measures;
end
data=Xtreinamento;
if (strcmp (treinamento,'Offline'))
rede.input.StaticData=data;
rede.input.AllData=data;
rede.input.labels=Ytreinamento;
rede.input.pesos=feature_weight_vector1;
[center,ModeNumber,Members,Membernumber,IDX,Boxparameter]=OldSODA(rede.input,gridsize,'Offline');
%[center,ModeNumber,Members,Membernumber,IDX,Boxparameter]=SODA(rede.input,gridsize,'Offline');
rede.input.Boxparameters=Boxparameter;

end
% figure
[numeroRegras numerocentros]=size(center); % Número de regras Geradas.
% T=unique(IDX);
% for i=1:1:length(T)
% colors = {'b.','r.','g.','c.','m.','kx','mx', 'bx','cx','rx','gx','yx','kx','mx', 'bo','co','ro','go','yo','ko','mo'};
% plot(data(IDX==T(i),1),data(IDX==T(i),2),colors{i},'linewidth',1,'markersize',16)
% hold on
% end
% hold on
% grid on
% xlabel('x-axis')
% ylabel('y-axis')
% set(gca, 'FontSize', 14)
%  q=1;
%   for p=1:1:numeroRegras
%       if(q>21)
%           q=1;
%       end
%           plot(center(p,1),center(p,2),'k*','linewidth',2,'markersize',20)
%       q=q+1;
%   end
% hold off
 %end
% [numeroPontos numeroVariaveis] = size(Xtreinamento);



%[numeroRegras numerocentros]=size(center); % Número de regras Geradas.
rede.numeroVariaveis = numeroVariaveis;% Número de variáveis do modelo
rede.numeroCentros = numerocentros;% O número de funções de pertinência é definido na entrada do modelo
% Número de neurônios da primeira camada é igual a quantidade de centros

rede.numeroNeuroniosFuzzy = numeroRegras;
rede.StaticData=data; %in the Evolving case
rede.StaticData2=data; %in the Evolving case
rede.StaticY=Ytreinamento;%in the Evolving case
rede.StaticUncertainty=unc;%in the Evolving case
rede.center=center;
rede.sigma=Boxparameter.SIGMA;
for i=1:size(center,1)
    for j=1:numeroVariaveis
        rede.funcaoPertinencia(j,i).centro = center(i,j);
        rede.funcaoPertinencia(j,i).sigma = Boxparameter.SIGMA(i,1);
    end
       
end

k=1;
l=1;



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
    elseif (strcmp (tipoNeuronio,'2nullunineuron')||strcmp (tipoNeuronio,'2uninullneuron'))
        pesos=randi([0 1],1,2);
         rede.neuronioFuzzy(i).g = pesos(1); % elemento identidade
         if(pesos(1)==1)
             rede.neuronioFuzzy(i).g2 = 1;
         else
    rede.neuronioFuzzy(i).g2 = pesos(2); % elemento identidade para uni-nullnorm
         end
         else
        pesos=rand(1,1,2);
        rede.neuronioFuzzy(i).g = pesos(1); % elemento identidade
    rede.neuronioFuzzy(i).g2 = pesos(2); % elemento identidade para uni-nullnorm
    end      
end


end