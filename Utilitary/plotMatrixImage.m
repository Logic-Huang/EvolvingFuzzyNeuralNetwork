function [] = plotMatrixImage(X, Xlabel, Ylabel, Title, gridStatus)

%% Imagem
imagesc(X);
axesColor = 0.5*ones(1,3);
set(gca, 'XColor', axesColor, 'YColor', axesColor , 'ZColor', axesColor)
colormap(hot(150));
colorbar('XColor', axesColor, 'YColor', axesColor , 'ZColor', axesColor)

%% Grid
if( nargin == 5 )
    if( strcmp(gridStatus, 'on') )
        grid on
    elseif( strcmp(gridStatus, 'off') )
        grid off
    end
end

%% Text
if( nargin >= 2 )
    if( ~isempty(Xlabel) )
        xlabel(Xlabel, 'FontName', 'Times', 'FontSize', 9)
    end
end
if( nargin >= 3 )
    if( ~isempty(Ylabel) )
        ylabel(Ylabel, 'FontName', 'Times', 'FontSize', 9)
    end
end
if( nargin >= 4 )
    if( ~isempty(Title) )
        title(Title, 'FontName', 'Times', 'FontSize', 9, 'FontWeight', 'bold')
    end
end