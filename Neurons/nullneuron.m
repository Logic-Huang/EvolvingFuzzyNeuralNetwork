%=========================================================================%
% Baseado em R. Yager and A. Rybalov,
% Nullnorm aggregation operators
% x- Entradas do Modelo
% w- Pesos Correspondentes
% g- Elemento Identidade
% t- t-Norma
% s- s-Norma
% h- transformação de relevância
% Saída - 
%=========================================================================%


function [ y hIdx  ] = nullneuron(x,w,g)
m=length(x); % m é o número de entradas
% L1- Os sinais são combinados individualmente com os pesos
for i=1:m
   h(i) = w(i)*x(i) + (1-w(i))*g; % h(w, a) = w · a +  w · g % Operador de transformação
end
y = g;

% L2- Operação de agregação de todas as combinações do primeiro nível
% usando a nullnorma.
for i=1:length(h)
	y = nullnorma(y,h(i),g); %
end
[aux hIdx] = max(h);