%=========================================================================%
%Proposed By Souza and Lughofer
% n-Uninorm aggregation operators
% x- Entradas do Modelo
% w- Pesos Correspondentes
% g- Elemento Identidade
% t- t-Norma
% s- s-Norma
% h- transformaqção de relevância
% Saída - 
%=========================================================================%


function [ y ] = nullunineuron(x,w,g,g2,z)
m=length(x); % m é o número de entradas
% L1- Os sinais são combinados individualmente com os pesos
for i=1:m
   h(i) = w(i)*x(i) + (1-w(i))*z; % h(w, a) = w · a +  w · g % Operador de transformação
end
y = z;

% L2- Operação de agregação de todas as combinações do primeiro nível
% usando a uninorma.
for i=1:length(h)
	 y = nulluninorm(y,h(i),g, g2, z);
end
[aux hIdx] = max(h);

