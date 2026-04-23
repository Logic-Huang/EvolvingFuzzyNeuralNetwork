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

function [ Ysaida] = terceiraCamadaCertainly(XValidacao, rede,bestSelectedVars, indicesSelecionados,normalizarz, tipofuncaoPertinencia, tipoNeuronio, tipoNeuronioSaida, opcao)
[numeroPontos numeroVariaveis] = size(XValidacao);
Ysaida(1:numeroPontos,1) = 0; % Vetor que receberá os valores de saída do modelo
z(1:numeroPontos,1:rede.numeroNeuroniosFuzzy) = 0; % Saída de cada unineuron no treinamento
a(1:rede.numeroNeuroniosFuzzy,1:rede.numeroVariaveis) = 0; % Funções de ativação

if (strcmp (opcao,'classification'))
    rede.neuronioFuzzyGold=[rede.neuronioFuzzy,rede.neuronioMaximo];
    rede.neuronioFuzzyGold=[rede.neuronioFuzzyGold,rede.neuronioMinimo];
    rede.funcaoPertinenciaGold=[rede.funcaoPertinencia,rede.funcaoPertinenciaMaximo];
    rede.funcaoPertinenciaGold=[rede.funcaoPertinenciaGold,rede.funcaoPertinenciaMinimo];
end

 rede.gv=[rede.v;rede.goldenv];
 
[n neuroniosgolden]=size(rede.funcaoPertinenciaGold);
goldenNeuronios=neuroniosgolden;
%Utiliza as funções de ativação conforme a função de pertinência
for i=1:numeroPontos
    for k=1:rede.numeroVariaveis
        for l=1:goldenNeuronios
            % Calcula a Função Gaussiana com os dados de Treinamento
            % juntamente com o valor de sigma e de centro das
            % funções de pertinência Gaussiana.
            %mf_type = {'trapmf','gbellmf','trimf','gaussmf','gauss2mf','smf','zmf','psigmf','dsigmf','pimf','sigmf'};
            if (strcmp (tipofuncaoPertinencia,'gaussmf'))
                ga(l,k) = gaussmf(XValidacao(i,k),[rede.funcaoPertinenciaGold(k,l).sigma rede.funcaoPertinenciaGold(k,l).centro]); % Funcao de ativacao Gaussiana
            end
            if(strcmp (tipofuncaoPertinencia,'trimf'))
                % funções de pertinência Triangulares.
                ga(l,k) = trimf(XValidacao(i,k), [rede.funcaoPertinenciaGold(k,l).a rede.funcaoPertinenciaGold(k,l).b rede.funcaoPertinenciaGold(k,l).c]); % Funcao de ativacao Gaussiana
            end
        end
    end
    r=1;
    
    %Utiliza o neurônio conforme a escolha
    for j=1:goldenNeuronios % Para cada Neurônio Fuzzy
        if(strcmp (tipoNeuronio,'unineuron'))
            z(i,j) = unineuron(ga(r,:), rede.neuronioFuzzyGold(j).w, rede.neuronioFuzzyGold(j).g); % Unineuron realiza a agregação do peso e da funçao de ativação
        end
        
        if(strcmp (tipoNeuronio,'andneuron'))
            z(i,j) = andneuron(ga(r,:), rede.neuronioFuzzyGold(j).w); % Andneuron realiza a agregação da entrada e do peso.
        end
        
        if(strcmp (tipoNeuronio,'orneuron'))
            z(i,j) = orneuron(ga(r,:), rede.neuronioFuzzyGold(j).w); % Orneuron realiza a agregação da entrada e do peso.
        end
        
        if(strcmp (tipoNeuronio,'nullneuron'))
            z(i,j) = nullneuron(ga(r,:), rede.neuronioFuzzyGold(j).w, rede.neuronioFuzzyGold(j).g); % Nullneuron realiza a agregação da entrada e do peso.
        end
        if(strcmp (tipoNeuronio,'uninullneuron'))
            z(i,j) = uninullneuron(ga(r,:), rede.neuronioFuzzyGold(j).w, rede.neuronioFuzzyGold(j).g, rede.neuronioFuzzyGold(j).g2, rede.neuronioFuzzyGold(j).z); % Nullneuron realiza a agregação da entrada e do peso.
        end
        if(strcmp (tipoNeuronio,'nullunineuron'))
            z(i,j) = nullunineuron(ga(r,:), rede.neuronioFuzzyGold(j).w, rede.neuronioFuzzyGold(j).g, rede.neuronioFuzzyGold(j).g2, rede.neuronioFuzzyGold(j).z); % Nullneuron realiza a agregação da entrada e do peso.
        end
        if(strcmp (tipoNeuronio,'2nullunineuron'))
            z(i,j) = twonullunineuron(ga(r,:), rede.neuronioFuzzyGold(j).w, rede.neuronioFuzzyGold(j).g, rede.neuronioFuzzyGold(j).g2); % Nullunineuron realiza a agregação da entrada e do peso.
        end
         if(strcmp (tipoNeuronio,'2uninullneuron'))
						z(i,j) = twouninullneuron(ga(r,:), rede.neuronioFuzzyGold(j).w, rede.neuronioFuzzyGold(j).g, rede.neuronioFuzzyGold(j).g2); % Uninullneuron realiza a agregação da entrada e do peso.
                      end
        r=r+1;
        if(r>goldenNeuronios) % para pegar todas as combinações das funções de ativação.
            r=1;
        end
    end
end
if(isempty(indicesSelecionados)==0) 
z=(z(:,indicesSelecionados));%Seleção dos Neurônios
end
%% NORMALIZAÇÃO DOS DADOS
if (normalizarz)
 %z = zscore(z);
 z=z./ sum(z);
end   
if(isempty(bestSelectedVars)==0) 
z=(z(:,bestSelectedVars));%Seleção dos Neurônios
end
  if (strcmp (tipoNeuronioSaida,'raf'))
    %z = [ones(numeroPontos,1),z];;
 else
  %Bias
 %z = [ones(numeroPontos,1),z];    
  end
  if(isempty(rede.gv))
 Ysaida = neuronioSaidaW(z, rede.v, tipoNeuronioSaida); % Calcula a saída usando um neurônio Clássico conforme função de ativação
  else
 Ysaida = neuronioSaidaW(z, rede.gv, tipoNeuronioSaida); % Calcula a saída usando um neurônio Clássico conforme função de ativação
  end
rede.neuronioFuzzyGold=[];
rede.gv=[];
rede.funcaoPertinenciaGold=[];
end
