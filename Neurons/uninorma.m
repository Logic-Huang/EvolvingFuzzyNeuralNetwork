%=========================================================================%
% Baseado em W. Pedrycz,
% Logic-based fuzzy neurocomputing with unineurons
% x- Entradas do Modelo
% y- Respostas do Modelo
% g- Elemento Identidade
% t- t-Norma
% s- s-Norma
% Saída - Uninorma dos dados apresentados
%=========================================================================%
function [ uninorma ] = uninorma(x,y,g) % U(x, y)

if (x < g && y < g) % if x, y pertence [0, g]
	uninorma = g*tNorma(x/g, y/g); % t-norma como Produto
elseif (x > g && y > g) % if x, y pertence (g, 1]
	uninorma = g + (1-g)*sNorma((x-g)/(1-g), (y-g)/(1-g)); % s-norma como soma probabilística
else 
% max(x, y) , if g pertence [0, 0.5]
% min(x, y) , if g pertence (0.5, 1]
	if (g > 0.5)
		uninorma = min(x,y);
	else
		uninorma = max(x,y);
	end
end