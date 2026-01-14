%%
%% This is a simple wrapper for the IEEEtran class
%% to provide compatibility with ieeecolor documentclass
%%
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{ieeecolor}[2025/01/14 v1.0 IEEE Color Journal Class]

%% Pass all options to IEEEtran
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{IEEEtran}}
\ProcessOptions\relax

%% Load the base IEEEtran class
\LoadClass{IEEEtran}

%% Define additional commands if needed
\newcommand{\journalname}{IEEE Transactions on Medical Imaging}

%% End of ieeecolor.cls