%=========================================================================%

% A Segunda camada ? formada por neuronios logicos. Cada um deles executa 
% uma agregação ponderada das saídas da primeira camada

% Entradas:
% Xtreinamento- Dados de entrada destinados ao treinamento da rede
% Ytreinamento - Dados de resposta destinados ao treinamento da rede
% rede -  Rede formada na primeira camada


% Algoritmo de treinamento: Extreme Learning Machine

% Saídas:

% rede formada após o treinamento
% Acuracia de treinamento
% Método de Poda- Automatic Relevance Determination

%=========================================================================%


function [ rede,bestSelectedVars, indicesSelecionados, ahn] = segundaCamadaARDAHN(Xtreinamento,Ytreinamento, rede, regularizar, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida)
[numeroPontos numeroVariaveis] = size(Xtreinamento);
[a b] = size(rede.funcaoPertinencia);
z(1:numeroPontos,1:rede.numeroNeuroniosFuzzy) = 0; % Saída de cada neurônio logico no treinamento
a(1:rede.numeroNeuroniosFuzzy,1:rede.numeroVariaveis) = 0; % Funções de ativação
bestSelectedVars=[];
indicesSelecionados=[];

     %Utiliza as funções de ativação conforme a função de pertinência
    for i=1:numeroPontos
		for k=1:rede.numeroVariaveis
				for l=1:b
               % Calcula a Função Gaussiana com os dados de Treinamento
                   if (strcmp (tipofuncaoPertinencia,'gaussmf'))
						a(l,k) = gaussmf(Xtreinamento(i,k),[rede.funcaoPertinencia(k,l).sigma rede.funcaoPertinencia(k,l).centro]); % Funcao de ativacao Gaussiana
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
    

   

if (regularizar)
 [newZ, newY]= centralizar(z,Ytreinamento);
  [bestSelectedVars]=ARDwipf(newZ,newY);  
if(isempty(bestSelectedVars)==0) 
 z=(z(:,bestSelectedVars));%Seleção dos Neurônios
end
end

 z = [ones(numeroPontos,1),z];
 %z = zscore(z); 
 z=z./ sum(z);
 % Atualização do Número de Neurônios
 rede.numeroNovosNeuroniosFuzzy=size(z,2);

 
  %AHN
[ahn,error] = train(z,Ytreinamento,rede.numeroNovosNeuroniosFuzzy, 0.1);

    fprintf('Quadratic error Medium Training: %.2f\n', error);
    fprintf('Quantity of Original Fuzzy Neurons: %2.2f%\n', rede.numeroNeuroniosFuzzy);
    fprintf('\nNumber of Fuzzy Neurons After Pruning: %2.2f%\n', rede.numeroNovosNeuroniosFuzzy); % caso seja regularizado, mostra os novos neuronios
    fprintf('\nCenters of AHN: %2.2f%\n', rede.numeroNovosNeuroniosFuzzy); % caso seja regularizado, mostra os novos neuronios
fprintf('\n-------------------------------------------------------------------------\n')
   

end