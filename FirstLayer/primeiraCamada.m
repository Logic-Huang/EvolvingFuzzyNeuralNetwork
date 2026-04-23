%=========================================================================%

% A primeira camada é composto por neurônios cujas funções de ativação 
% são as funções de pertinência gaussianas de conjuntos fuzzy  do 
% espaço de entrada.

% Entradas:
% Xtreinamento- Dados de entrada destinados ao treinamento da rede
% Ytreinamento - Dados de resposta destinados ao treinamento da rede
% numeroFuncoesPertinencia - Quantidade de funções que vão ser utilizados no
% modelo
%obs: caso deseje trocar o tipo de função de pertinência é só
%consultar os tipos possiveis para o modelo genfis1 na documentação do
%método.


% Algoritmo de definição de regras: genfis1 (Sugeno) para numeroVariaveis
% <=6 ou numeroFuncoesPertinencia <=3 mygenfis1 
%(adaptado com geração aleatoria de variáveis)

% Saídas:

% rede formada com as Funções de Pertinência

%=========================================================================%

function [rede, feature_weight_vector1] = primeiraCamada(Xtreinamento,Ytreinamento, numeroFuncoesPertinencia, imprime, tipofuncaoPertinencia,nomestext, numerlinesNames, imprimeRules, opcao, tipoPeso, tipoNeuronio)
[numeroPontos numeroVariaveis] = size(Xtreinamento);
% Granulação do espaço de entrada 
%Utiliza a variável dados que contém N+1 colunas onde as N representam os valores de entrada e a coluna
%adicional representa as respostas de saída.
%Ultizado um gerador de funções de pertinências conforme o tipo do tipo Sugeno
%mf_type = {'trapmf','gbellmf','trimf','gaussmf','gauss2mf','smf','zmf','psigmf','dsigmf','pimf','sigmf'};
if (strcmp (opcao,'multclass'))
Ynum=bi2de(Ytreinamento);
else
    Ynum=Ytreinamento;
end
dados = [Xtreinamento Ynum]; %une os dados
if (strcmp (tipofuncaoPertinencia,'gaussmf'))
tipoFuncaoPertinencia = char('gaussmf');
end
if (strcmp (tipofuncaoPertinencia,'trimf'))
tipoFuncaoPertinencia = char('trimf');
end
% Se a base de dados utilizada possuir um número de variáveis menor ou
% igual do que seis e o número de funçÕes de pertinência for menor ou igual a 3,
%aplica-se o genfis1, senão aplica-se o gerador aleatório de regras.
if (numeroVariaveis<5 && numeroFuncoesPertinencia<=10)
matrizPertinencia = genfis1(dados,numeroFuncoesPertinencia,tipoFuncaoPertinencia);
else
matrizPertinencia = mygenfis1(dados,numeroFuncoesPertinencia,tipoFuncaoPertinencia);    
end
[numeroPontos numeroVariaveis] = size(Xtreinamento);

% Definição de variáveis da rede
if(imprime)

[x,mf] = plotmf(matrizPertinencia,'input',2);
subplot(2,1,1), plot(x,mf)
if (strcmp (tipoFuncaoPertinencia,'gaussmf'))
xlabel('Membership Function (gaussmf)')
end
if (strcmp (tipoFuncaoPertinencia,'trimf'))
xlabel('Membership Function (trimf)')
end
end

if(imprimeRules)
    %matrizPertinencia=addvar(matrizPertinencia,'input','v1', [70 199]);
    %matrizPertinencia=addmf(matrizPertinencia,'input',1,'poor','trimf',[1.5 0]);
    %matrizPertinencia=addmf(matrizPertinencia,'input',1,'excellent','trimf',[1.5 10]);
   
   rede.rules= showrule(matrizPertinencia);
    [numberofRules sizerule] = size(rede.rules);
    
    for rulenumber=1:numberofRules
        regra=rede.rules(rulenumber,:);
    for h=1:numerlinesNames
    n=num2str(h);
    regra= strrep(regra(1,:),['input' n],nomestext{1}{h}); %Substitui as palavras
    end
    rede.finalrule{rulenumber}=regra;
    end
   %ruleedit(matrizPertinencia);
   %plotfis(matrizPertinencia)
   %rede.finalrule{indice} print each rule
end

numeroRegras=size(matrizPertinencia.rule,2); % Número de regras Geradas.
rede.numeroVariaveis = numeroVariaveis;% Número de variáveis do modelo
rede.numeroFuncaoPertinencia = numeroFuncoesPertinencia;% O número de funções de pertinência é definido na entrada do modelo
% Número de neurônios da primeira camada é igual a quantidade de funções de pertinência para cada variável de entrada (número de regras)
%Problema Exponencial
rede.numeroNeuroniosFuzzy = numeroRegras;
rede.regras=matrizPertinencia;

% Genfis1 é utilizado para encontrar as funções de pertinência dos neurônios da
% primeira camada
if (strcmp (tipoFuncaoPertinencia,'trimf'))
for i=1:rede.numeroNeuroniosFuzzy
    for j=1:numeroVariaveis
        indiceFuncaoPertincencia = matrizPertinencia.rule(i).antecedent(j);
        rede.funcaoPertinencia(j,i).a = matrizPertinencia.input(j).mf(indiceFuncaoPertincencia).params(1); %a
        rede.funcaoPertinencia(j,i).b = matrizPertinencia.input(j).mf(indiceFuncaoPertincencia).params(2); %b
        rede.funcaoPertinencia(j,i).c = matrizPertinencia.input(j).mf(indiceFuncaoPertincencia).params(3); %c
    end  
end
end

if (strcmp (tipoFuncaoPertinencia,'gaussmf'))
for i=1:rede.numeroNeuroniosFuzzy
    for j=1:numeroVariaveis
        indiceFuncaoPertincencia = matrizPertinencia.rule(i).antecedent(j);
        rede.funcaoPertinencia(j,i).centro = matrizPertinencia.input(j).mf(indiceFuncaoPertincencia).params(2); %centro
        rede.funcaoPertinencia(j,i).sigma = matrizPertinencia.input(j).mf(indiceFuncaoPertincencia).params(1); %sigma
    end  
end
end

k=1;
l=1;
Ytreinamento(Ytreinamento==-1,:) = 0;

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