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
function [ nullnorma ] = nullnorma(x,y,u) % U(x, y)

if (x < u && y < u) % if x, y pertence [0, g]
	nullnorma = u*sNorma(x/u, y/u); % t-norma como Produto
elseif (x > u && y > u) % if x, y pertence (g, 1]
	nullnorma = u + (1+u)*tNorma((x-u)/(1-u), (y-u)/(1-u)); % s-norma como soma probabilística
else 
	
		if (u > 0.5)
		nullnorma = min(x,y);
	else
		nullnorma = max(x,y);
	end
end