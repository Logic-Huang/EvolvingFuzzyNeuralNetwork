%=========================================================================%

% A Terceira camada é chamada de Camada de Saída. Ela utiliza um neurônio 
% clássico linear(chamado de W) responsável por calcular a saída da rede. 

% Entradas:

% Xvalidacao- Dados de entrada destinados a validação da rede
% rede -  Rede formada na primeira camada


% Saída da rede é calculada usando um neurônio clássico

% Saídas:

% Ysaida- Saída da Rede

%=========================================================================%

function [ Ysaida] = terceiraCamada(XValidacao, rede,bestSelectedVars, indicesSelecionados,normalizarz, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida,opcao)
[numeroPontos numeroVariaveis] = size(XValidacao);
Ysaida(1:numeroPontos,1) = 0; % Vetor que receberá os valores de saída do modelo
z(1:numeroPontos,1:rede.numeroNeuroniosFuzzy) = 0; % Saída de cada unineuron no treinamento
a(1:rede.numeroNeuroniosFuzzy,1:rede.numeroVariaveis) = 0; % Funções de ativação


  for i=1:numeroPontos
		for k=1:rede.numeroVariaveis
				for l=1:rede.numeroNeuroniosFuzzy
               % Calcula a Função Gaussiana com os dados de Treinamento
                   % juntamente com o valor de sigma e de centro das
                   % funções de pertinência Gaussiana.
                   if (strcmp (tipofuncaoPertinencia,'gaussmf'))
						a(l,k) = gaussmf(XValidacao(i,k),[rede.funcaoPertinencia(k,l).sigma rede.funcaoPertinencia(k,l).centro]); % Funcao de ativacao Gaussiana
                   end
                   if(strcmp (tipofuncaoPertinencia,'trimf'))     
                        % funções de pertinência Triangulares.
                        a(l,k) = trimf(XValidacao(i,k), [rede.funcaoPertinencia(k,l).a rede.funcaoPertinencia(k,l).b rede.funcaoPertinencia(k,l).c]); % Funcao de ativacao Gaussiana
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
						z(i,j) = nullneuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g); % NullNeuron realiza a agregação da entrada e do peso.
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
						z(i,j) = twouninullneuron(a(r,:), rede.neuronioFuzzy(j).w, rede.neuronioFuzzy(j).g, rede.neuronioFuzzy(j).g2); % Uninullneuron realiza a agreação da entrada e do peso.
                      end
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
 z = zscore(z);
  %z=z./ sum(z);
end   
if(isempty(bestSelectedVars)==0) 
z=(z(:,bestSelectedVars));%Seleção dos Neurônios
end
  if (strcmp (tipoNeuronioSaida,'raf'))
    %z = [ones(numeroPontos,1),z];;
 else
  %Bias
 z = [ones(numeroPontos,1),z];    
 end
 if (strcmp (opcao,'multclass'))
Ysaida = neuronioSaidaW(z, rede.vm,tipoNeuronioSaida); % Calcula as saidas do modelo usando neurônio cássico
 else
     Ysaida = neuronioSaidaW(z, rede.v, tipoNeuronioSaida); % Calcula a saída usando um neurônio Clássico conforme função de ativação
 end
end
