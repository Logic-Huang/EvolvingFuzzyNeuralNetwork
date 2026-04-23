%=========================================================================%

% A Segunda camada é formada por unineurôns. Cada unineuron executa 
% uma agregação ponderada das saídas da primeira camada

% Entradas:
% Xtreinamento- Dados de entrada destinados ao treinamento da rede
% Ytreinamento - Dados de resposta destinados ao treinamento da rede
% rede -  Rede formada na primeira camada


% Algoritmo de treinamento: Extreme Learning Machine

% Saídas:

% rede formada após o treinamento
% Erro quadrado médio (RMSE)
% Método de Regularização: ElasticNet 

%=========================================================================%


function [ rede,bestSelectedVars, indicesSelecionados] = segundaCamadaElasticNet(Xtreinamento,Ytreinamento, rede, normalizarz, gamma, bt, regularizar)
[numeroPontos numeroVariaveis] = size(Xtreinamento);
z(1:numeroPontos,1:rede.numeroNeuroniosFuzzy) = 0; % Saída de cada unineuron no treinamento
a(1:rede.numeroNeuroniosFuzzy,1:rede.numeroVariaveis) = 0; % Funções de ativação
%compatibilidade(1:numeroNeuroniosFuzzy,1)=0;
bestSelectedVars=[];
indicesSelecionados=[];
     %Utiliza as funções de ativação e o Unineuron
    for i=1:numeroPontos
		for k=1:rede.numeroVariaveis
				for l=1:rede.numeroNeuroniosFuzzy
               % Calcula a Função Gaussiana com os dados de Treinamento
                   % juntamente com o valor de sigma e de centro das
                   % funções de pertinência Gaussianas.
						a(l,k) = gaussmf(Xtreinamento(i,k),[rede.funcaoPertinencia(k,l).sigma rede.funcaoPertinencia(k,l).centro]); % Funcao de ativacao Gaussiana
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
    
   if (rede.numeroNeuroniosFuzzy >200) 
    % Verificar a relevância do neurônio para o modelo e escolher os mais
    % relevantes para a operação- Filtro de neurönios (Lc).
   somaColunas=sum(z);
   somaColunas=somaColunas';
   [ordenados, indices]=sort(somaColunas , 'descend');
   valorSelecionado=200;
   indicesSelecionados=(indices(1:valorSelecionado,1));%Seleciona a quantidade de neurônios mais importantes.
   z=(z(:,indicesSelecionados));%Seleção dos Neurônios pelo filtro Lc
  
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
  %Método ElasticNet- Utilizado para escolher Neurônios mais significativos.
    
    if (regularizar)
        [newZ, newY]= centralizar(z,Ytreinamento);
        delta = 1e-3;
        delta2 = 1e-4;
        [bestSelectedVars valores info] = elasticNet(newZ, newY, delta, delta2, false, true);
        
    end
if(isempty(bestSelectedVars)==0) 
 z=(z(:,bestSelectedVars));%Seleção dos Neurônios
 end

% Atualização do Número de Neurônios
 rede.numeroNovosNeuroniosFuzzy=size(z,2);
 
   %Bias
 z = [ones(numeroPontos,1),z];
 
  % Algoritmo de Aprendizagem - Extreme Leaning Machine
    
    % Pesos da Saida pela Pseudo-Inversa 
    rede.v = pinv(z)*Ytreinamento;
    
    
%Mostra os resultados da acurácia do treinamento.
fprintf('-------------------------------------------------------------------------\n')
Ysaida = neuronioSigmoidalW(z, rede.v); % Calcula as saidas do modelo usando neurônio cássico
    acertoTreino = length( Ytreinamento(Ysaida==Ytreinamento) );%conta quantidade de acertos
    acuraciaTreino = (acertoTreino*100)/length(Ytreinamento); %Percentual de acerto
    fprintf('Acurãcia de Treinamento: %.2f\n', acuraciaTreino); % Imprime na tela o Percentual.
    fprintf('Quantidade de Neurônios Nebulosos Originais: %2.2f%\n', rede.numeroNeuroniosFuzzy);
        if(regularizar)
        fprintf('\nQuantidade de Neurônios Nebulosos Após a Regularização: %2.2f%\n', rede.numeroNovosNeuroniosFuzzy); % caso seja regularizado, mostra os novos neuronios
        end
fprintf('\n-------------------------------------------------------------------------\n')
   

end