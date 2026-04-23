
%=========================================================================%

% Neurônio Clássico Linear W. Calcula o valor y de saída da rede.
% onde z0 = 1, v0 é a bias, e zj e vj, j = 1,..., l 
% são a saída de cada unineuron da segunda camada e o seu peso 
% correspondente, respectivamente.

% Entradas:

% x- Representa a saída de cada unineuron na segunda camada.
% w - Pesos da rede
% bias- bias


% Saída da rede é calculada usando um neurônio clássico Sigmoidal

% Saídas:

% y- Saída calculada

% 2018- O neurônio de saída pode alterar conforme a escolha do algoritmo.

%=========================================================================%
function [y] = neuronioSaidaW(x,w,funcao)
%x1 = [ones(size(x,1),1),x];

    val=activationNeuron(x,w,funcao);
    y=val;

end
