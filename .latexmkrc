# XeLaTeX is required (fontspec); SyncTeX keeps PDF <-> source navigation in the editor working
$pdf_mode = 5;
add_cus_dep('glo', 'gls', 0, 'run_makeglossaries');
add_cus_dep('acn', 'acr', 0, 'run_makeglossaries');
sub run_makeglossaries {
    my ($base_name, $path) = fileparse($_[0]);
    pushd $path;
    my $return = system "makeglossaries", $base_name;
    popd;
    return $return;
}
push @generated_exts, 'glo', 'gls', 'glg', 'acn', 'acr', 'alg';
$xelatex = 'xelatex -synctex=1 %O %S';
