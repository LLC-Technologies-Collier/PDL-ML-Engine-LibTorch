use strict;
use warnings;
use ExtUtils::MakeMaker;

WriteMakefile(
  NAME          => 'PDL::ML::Engine::LibTorch',
  DISTNAME      => 'PDL-ML-Engine-LibTorch',
  VERSION_FROM  => 'lib/PDL/ML/Engine/LibTorch.pm',
  ABSTRACT_FROM => 'lib/PDL/ML/Engine/LibTorch.pm',
  AUTHOR        => 'C.J. Collier <cjac@google.com>',
  LICENSE       => 'perl_5',
  MIN_PERL_VERSION => '5.016',
  PREREQ_PM     => { 'Alien::LibTorch' => 0 },
  TEST_REQUIRES => { 'Test::More' => '0.96' },
  META_MERGE => {
    'meta-spec' => { version => 2 },
    resources => {
      repository => { type => 'git', url => 'https://github.com/PDLPorters/PDL-ML-Engine-LibTorch.git', web => 'https://github.com/PDLPorters/PDL-ML-Engine-LibTorch' },
      bugtracker => { web => 'https://github.com/PDLPorters/PDL-ML-Engine-LibTorch/issues' },
    },
  },
);
