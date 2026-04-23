%=========================================================================%

% A Segunda camada é formada por neuronios logicos. Cada um deles executa 
% uma agregação ponderada das saídas da primeira camada

% Entradas:
% Xtreinamento- Dados de entrada destinados ao treinamento da rede
% Ytreinamento - Dados de resposta destinados ao treinamento da rede
% rede -  Rede formada na primeira camada


% Algoritmo de treinamento: Extreme Learning Machine

% Saídas:

% rede formada após o treinamento
% Acuracia de treinamento
% Método de Poda- F-Score 

%=========================================================================%


function [ rede,bestSelectedVars, indicesSelecionados] = segundaCamadaFScore(Xtreinamento,Ytreinamento, rede, normalizarz, regularizar, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, opcao, maior, menor, primeiracamadaopcao)
[numeroPontos numeroVariaveis] = size(Xtreinamento);
z(1:numeroPontos,1:rede.numeroNeuroniosFuzzy) = 0; % Saída de cada neurônio logico no treinamento
a(1:rede.numeroNeuroniosFuzzy,1:rede.numeroVariaveis) = 0; % Funções de ativação
bestSelectedVars=[];
indicesSelecionados=[];
     %Utiliza as funções de ativação conforme a função de pertinência
    for i=1:numeroPontos
		for k=1:rede.numeroVariaveis
				for l=1:rede.numeroNeuroniosFuzzy
               % Calcula a Função Gaussiana com os dados de Treinamento
                   % juntamente com o valor de sigma e de centro das
                   % funções de pertinência Gaussiana.
                   %mf_type = {'trapmf','gbellmf','trimf','gaussmf','gauss2mf','smf','zmf','psigmf','dsigmf','pimf','sigmf'};
                   if (strcmp (tipofuncaoPertinencia,'gaussmf'))
						a(l,k) = gaussmf(Xtreinamento(i,k),[rede.funcaoPertinencia(k,l).sigma rede.funcaoPertinencia(k,l).centro]); % Funcao de ativacao Gaussiana
                   end
                   if(strcmp (tipofuncaoPertinencia,'trimf'))     
                        % funções de pertinência Triangulares.
                        a(l,k) = trimf(Xtreinamento(i,k), [rede.funcaoPertinencia(k,l).a rede.funcaoPertinencia(k,l).b rede.funcaoPertinencia(k,l).c]); % Funcao de ativacao Gaussiana
                   end
                   end
        end
        r=1;
        %Utiliza o neurônio conforme a escolha
        for j=1:rede.numeroNeuroniosFuzzy % Para cada Neurônio Fuzzy
                    if(strcmp (tipoNeuronio,'unineuron'))
						z(i,j) = unineuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g); % Unineuron realiza a agregação do peso e da funçao de ativação
                    end
                    
                     if(strcmp (tipoNeuronio,'andneuron'))
						z(i,j) = andneuron(a(r,:), rede.neuronioFuzzy(j).w); % Andneuron realiza a agregação da entrada e do peso.
                     end
                     
                      if(strcmp (tipoNeuronio,'orneuron'))
						z(i,j) = orneuron(a(r,:), rede.neuronioFuzzy(j).w); % Orneuron realiza a agregação da entrada e do peso.
                      end
                      
                      if(strcmp (tipoNeuronio,'nullneuron'))
						z(i,j) = nullneuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g); % Nullneuron realiza a agregação da entrada e do peso.
                      end
                        if(strcmp (tipoNeuronio,'uninullneuron'))
						z(i,j) = uninullneuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g, rede.neuronioFuzzy(j).g2, rede.neuronioFuzzy(j).z); % Nullneuron realiza a agregação da entrada e do peso.
                        end
                       if(strcmp (tipoNeuronio,'nullunineuron'))
						z(i,j) = nullunineuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g, rede.neuronioFuzzy(j).g2, rede.neuronioFuzzy(j).z); % Nullneuron realiza a agregação da entrada e do peso.
                       end
                      if(strcmp (tipoNeuronio,'2nullunineuron'))
						z(i,j) = twonullunineuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g, rede.neuronioFuzzy(j).g2); % Nullunineuron realiza a agregação da entrada e do peso.
                      end
                       if(strcmp (tipoNeuronio,'2uninullneuron'))
						z(i,j) = twouninullneuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g, rede.neuronioFuzzy(j).g2); % Uninullneuron realiza a agregação da entrada e do peso.
                      end
                        r=r+1;
                        if(r>rede.numeroNeuroniosFuzzy) % para pegar todas as combinações das funções de ativação.
                            r=1;
                        end
        end
    end
    
   if (rede.numeroNeuroniosFuzzy >200) 
    %Verificar a relevância do neurônio para o modelo e escolher os mais
    %relevantes para a operação- Filtro de neurönios (Lc).
   somaColunas=sum(z);
   somaColunas=somaColunas';
   [ordenados, indices]=sort(somaColunas , 'descend');
   valorSelecionado=200;
   indicesSelecionados=(indices(1:valorSelecionado,1));%Seleciona a quantidade de neurônios mais importantes.
   z=(z(:,indicesSelecionados));%Seleção dos Neurônios pelo filtro Lc
  
   end  
   

%% NORMALIZAÇÃO DOS DADOS
 newz= [z Ytreinamento];
 positivos = find(Ytreinamento>=0);
 negativos = find(Ytreinamento<0);

 zp=(newz(positivos,:));%Seleção das entradas positivas
 zn=(newz(negativos,:));%Seleção das entradas negativas
 %F1=f1score(z);
 [value F1]=F2scoreForELM(zp, zn);
 media=mean(value');
 value=value';
 F1=F1';
 select1=(find(value>media));
 [linhas, colunas]= size(select1);
 F1=(F1(1:linhas,1));
  bestSelectedVars = F1;   
if(isempty(bestSelectedVars)==0) 
 z=(z(:,bestSelectedVars));%Seleção dos Neurônios
 end

% Atualização do Número de Neurônios
 rede.numeroNovosNeuroniosFuzzy=size(z,2);
 
 if (strcmp (tipoNeuronioSaida,'raf'))
    %z = [ones(numeroPontos,1),z];;
 else
  %Bias
 z = [ones(numeroPontos,1),z];    
 end

 
  % Algoritmo de Aprendizagem - Extreme Leaning Machine
    
    % Pesos da Saida pela Pseudo-Inversa 
    rede.v = pinv(z)*Ytreinamento;
    % faster method 1
 %C=2^5; %fator C de regularizacao
 %rede.v=inv(eye(size(z,2))/C+z' * z) * z' * Ytreinamento;
    
%Mostra os resultados da acurácia do treinamento.
fprintf('-------------------------------------------------------------------------\n')
Ysaida = neuronioSaidaW(z, rede.v,tipoNeuronioSaida); % Calcula as saidas do modelo usando neurônio cássico

if (strcmp (tipoNeuronioSaida,'relu'))
Ysaida(Ysaida==0,:) = -1;
end

if (strcmp (opcao,'regression')|| strcmp (opcao,'series') )
    e = Ytreinamento-Ysaida; % Calcula a diferenca entre a saida obtida e a saida esperada.
    erroQuadradoMedio = sqrt(sum(e.^2)/numeroPontos); % Calcula o Erro quadrado medio do treinamento
    fprintf('Erro quadrado medio: %.4f\n', erroQuadradoMedio); % Imprime na tela o erro quadrado medio.
    fprintf('Quantidade de Neurônios Nebulosos Originais: %2.2f%\n', rede.numeroNeuroniosFuzzy);
    PlotResults(Ytreinamento, Ysaida, 'Regression') 
    if(regularizar)
        fprintf('\nQuantidade de Neurônios Nebulosos Após a Regularização: %2.2f%\n', rede.numeroNovosNeuroniosFuzzy); % caso seja regularizado, mostra os novos neuronios
        end
else
        if (strcmp (opcao,'multclass'))
    Ysaida=abs(Ysaida);
    Ysaida=round(Ysaida);
    Ysaida(Ysaida>maior,:) = maior;
    Ysaida(Ysaida<=menor,:) = menor;
    end
    Ysaida=sign(Ysaida);
	acertoTreino = length( Ytreinamento(Ysaida==Ytreinamento) );%conta quantidade de acertos
    acuraciaTreino = (acertoTreino*100)/length(Ytreinamento); %Percentual de acerto
    fprintf('Acuracia de Treinamento: %.2f\n', acuraciaTreino); % Imprime na tela o Percentual.
    fprintf('Quantidade de Neurônios Nebulosos Originais: %2.2f%\n', rede.numeroNeuroniosFuzzy);
        if(regularizar)
        fprintf('\nQuantidade de Neurônios Nebulosos Após a Regularização: %2.2f%\n', rede.numeroNovosNeuroniosFuzzy); % caso seja regularizado, mostra os novos neuronios
        end
end
fprintf('\n-------------------------------------------------------------------------\n')
   

end