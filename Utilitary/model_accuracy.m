function [acuraciaTeste]=model_accuracy(XValidacao, Yteste, rede,bestSelectedVars, indicesSelecionados,normalizarz)
[numeroPontos numeroVariaveis] = size(XValidacao);
Ysaida(1:numeroPontos,1) = 0; % Vetor que receberá os valores de saída do modelo
z(1:numeroPontos,1:rede.numeroNeuroniosFuzzy) = 0; % Saída de cada unineuron no treinamento
a(1:rede.numeroNeuroniosFuzzy,1:rede.numeroVariaveis) = 0; % Funções de ativação


for i=1:numeroPontos
		for k=1:rede.numeroVariaveis
				for l=1:rede.numeroNeuroniosFuzzy
                    % Calcula a Função Gaussiana com os dados de Validação
                   % juntamente com o valor de sigma e de centro das
                   % funções de pertinência.
						a(l,k) = gaussmf(XValidacao(i,k),[rede.funcaoPertinencia(k,l).sigma rede.funcaoPertinencia(k,l).centro]); % Funcao de ativacao Gaussiana
				end
        end
         
        r=1;
        for j=1:rede.numeroNeuroniosFuzzy % Para cada Neurônio Fuzzy
						z(i,j) = unineuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g); % Unineuron realiza a agregação do peso e da funçao de ativação
                        %z(i,j) = andneuron(a(r,:), rede.neuronioFuzzy(j).w); % Andneuron realiza a agregação da entrada e do peso.
                        r=r+1;
                        if(r>rede.numeroNeuroniosFuzzy) % para pegar todas as combinações das funções de ativação.
                            r=1;
                        end
        end
end
if(isempty(indicesSelecionados)==0) 
z=(z(:,indicesSelecionados));%Seleção dos Neurônios
end
%% NORMALIZAÇÃO DOS DADOS
if (normalizarz)
 [nLin, nCol] = size(z);
    for j=1:nCol,
        media  = mean( z(:,j) ); % Média da j-ésima variável (coluna);
        desvio = std( z(:,j) );  % Desvio-Padrão da j-ésima variável (coluna);
        for i=1:nLin,
            % Subtrai a média e divide pelo desvio padrão
            z(i,j) = ( z(i,j) - media )/desvio;
        end
    end
 end   
if(isempty(bestSelectedVars)==0) 
z=(z(:,bestSelectedVars));%Seleção dos Neurônios
end
 z = [ones(numeroPontos,1),z];
Ysaida = neuronioSigmoidalWSeries(z, rede.v); % Calcula a saída usando um neurônio Clássico linear
e = Ysaida-Yteste; % Calcula a diferen?a entre a saida obtida e a sa?da esperada.
    acuraciaTeste = sqrt(sum(e.^2)/numeroPontos); % Calcula o Erro quadrado m?dio do treinamento
   
